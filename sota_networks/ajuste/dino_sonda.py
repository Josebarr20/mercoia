"""DINOv2 congelado (CLS + media de parches, original + espejo) + regresión logística, con la MISMA validación cruzada
por fotos que cv.py (StratifiedGroupKFold, 5 pliegues, semilla 42). Compara, para cada fruta:
  - por_fruta: un clasificador por fruta (como hoy)
  - unificado: un solo clasificador con las 7 clases de las tres frutas; se mide sobre las imágenes de cada fruta,
    eligiendo solo entre sus clases (la app ya sabe qué fruta es) y sin esa ayuda (errores entre frutas cuentan).
Además entrena con todo data_v2_512 y mide la prueba final reservada (inferencia/<fruta>_test).
Las características se guardan en feats/<modelo>_<res>.npz (la 2.ª corrida no vuelve a pasar por la GPU).

Uso:  python dino_sonda.py --modelos dinov2_vits14 dinov2_vitb14 dinov2_vitl14 --res 224 448 --gpu 1
Salida: resultados_dino.csv
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import datasets, transforms

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent.parent
sys.path.insert(0, str(RAIZ / "Algorithm" / "codes"))
import efficenet as base  # noqa: E402

FRUTAS = ["mora", "pina", "banano"]


def cuadrado(im):
  """Rellena con blanco hasta un cuadrado: el fruto entra completo, sin deformarse ni recortarse."""
  lado = max(im.size)
  c = Image.new("RGB", (lado, lado), "white")
  c.paste(im, ((lado - im.width) // 2, (lado - im.height) // 2))
  return c


def listar(data):
  ds = datasets.ImageFolder(data)
  tr = [(p, ds.classes[c]) for p, c in ds.samples]
  te = []
  for f in FRUTAS:
    d = RAIZ / "inferencia" / f"{f}_test"
    with open(d / "etiquetas.csv", encoding="utf-8") as fh:
      te += [(str(d / r["imagen"]), r["clase"]) for r in csv.DictReader(fh)]
  return tr, te


@torch.no_grad()
def extraer(modelo, res, items, device, lote=32):
  bb = torch.hub.load("facebookresearch/dinov2", modelo).to(device).eval().half()
  tf = transforms.Compose([transforms.Resize((res, res), interpolation=transforms.InterpolationMode.BICUBIC),
                           transforms.ToTensor(), transforms.Normalize(base.IMAGENET_MEAN, base.IMAGENET_STD)])
  out = []
  for i in range(0, len(items), lote):
    x = torch.stack([tf(cuadrado(Image.open(p).convert("RGB"))) for p, _ in items[i:i + lote]]).to(device).half()
    f = 0
    for v in (x, x.flip(3)):
      o = bb.forward_features(v)
      f = f + torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1).float()
    out.append((f / 2).cpu().numpy())
  return np.concatenate(out)


def clf(C):
  return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def oof(X, y, g, C, seed=42):
  P = np.zeros((len(y), y.max() + 1))
  for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
    P[te] = clf(C).fit(X[tr], y[tr]).predict_proba(X[te])
  return P


def medir(y, pred, clases):
  # labels fijas: una predicción de otra fruta (-1) cuenta como error, no como una clase extra con F1 = 0
  return {"f1": round(f1_score(y, pred, average="macro", labels=range(len(clases))), 4),
          "recall": {c: round(float(r), 3) for c, r in zip(clases, recall_score(y, pred, average=None, labels=range(len(clases))))}}


def main(a):
  device = torch.device(f"cuda:{a.gpu}")
  tr, te = listar(a.data)
  clases = sorted({c for _, c in tr})
  ytr = np.array([clases.index(c) for _, c in tr]); yte = np.array([clases.index(c) for _, c in te])
  g = np.array([base.llave_de_grupo(Path(p).name, "fruto") for p, _ in tr])
  fr_tr = np.array([c.split("_")[0] for _, c in tr]); fr_te = np.array([c.split("_")[0] for _, c in te])
  (AQUI / "feats").mkdir(exist_ok=True)
  filas = []
  for modelo in a.modelos:
    for res in a.res:
      cache = AQUI / "feats" / f"{modelo}_{res}.npz"
      if cache.exists():
        z = np.load(cache); Xtr, Xte = z["Xtr"], z["Xte"]
      else:
        print(f"extrayendo {modelo} @ {res} ...", flush=True)
        Xtr = extraer(modelo, res, tr, device); Xte = extraer(modelo, res, te, device)
        np.savez(cache, Xtr=Xtr, Xte=Xte, nombres=[Path(p).name for p, _ in tr])
      for C in a.C:
        # un solo modelo para las tres frutas
        Pu = oof(Xtr, ytr, g, C)
        Pu_te = clf(C).fit(Xtr, ytr).predict_proba(Xte)
        for f in FRUTAS:
          ic = [i for i, c in enumerate(clases) if c.startswith(f + "_")]
          m, mt = fr_tr == f, fr_te == f
          # mapeo de índices globales -> locales de la fruta
          loc = {gi: li for li, gi in enumerate(ic)}
          y_f, yt_f = np.array([loc[v] for v in ytr[m]]), np.array([loc[v] for v in yte[mt]])
          cl_f = [clases[i] for i in ic]
          # por fruta
          P = oof(Xtr[m], y_f, g[m], C)
          Pt = clf(C).fit(Xtr[m], y_f).predict_proba(Xte[mt])
          # unificado: restringido a las clases de la fruta / sin restringir (otra fruta = error)
          pu_r = Pu[m][:, ic].argmax(1); pu_rt = Pu_te[mt][:, ic].argmax(1)
          pu_l = np.array([loc.get(v, -1) for v in Pu[m].argmax(1)])
          for esquema, po, pt in (("por_fruta", P.argmax(1), Pt.argmax(1)), ("unificado", pu_r, pu_rt),
                                  ("unificado_sin_ayuda", pu_l, np.array([loc.get(v, -1) for v in Pu_te[mt].argmax(1)]))):
            o, t = medir(y_f, po, cl_f), medir(yt_f, pt, cl_f)
            fila = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "modelo": modelo, "res": res, "C": C,
                    "fruta": f, "esquema": esquema, "f1_oof": o["f1"], "f1_test": t["f1"],
                    "recall_oof": json.dumps(o["recall"]), "recall_test": json.dumps(t["recall"])}
            filas.append(fila)
            print(f"{modelo:14s} {res} C={C:<5} {f:6s} {esquema:20s} F1 OOF {o['f1']:.3f}  test {t['f1']:.3f}  {o['recall']}", flush=True)
  ruta = AQUI / "resultados_dino.csv"
  nuevo = not ruta.exists()
  with open(ruta, "a", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(filas[0]))
    if nuevo:
      w.writeheader()
    w.writerows(filas)


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--modelos", nargs="+", default=["dinov2_vits14", "dinov2_vitb14"])
  p.add_argument("--res", nargs="+", type=int, default=[224])
  p.add_argument("--C", nargs="+", type=float, default=[0.1, 1.0])
  p.add_argument("--data", default=str(RAIZ / "Algorithm" / "data_v2_512"))
  p.add_argument("--gpu", type=int, default=1)
  main(p.parse_args())
