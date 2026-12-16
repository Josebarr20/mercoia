"""Ajuste de hiperparámetros con validación cruzada por fotos (StratifiedGroupKFold).

Por qué: con el reparto 70/15/15 la validación y la prueba tienen ~6 frutos enfermos (banano) y el F1 salta
0.1 por cada imagen; elegir hiperparámetros así es elegir al azar. Aquí cada configuración se entrena K veces y
TODAS las imágenes quedan evaluadas una vez fuera de su pliegue (OOF): el F1 sale de 41-194 enfermos, no de 6.

Cada pliegue entrena un número FIJO de épocas (sin elegir época con el pliegue de prueba, que sería hacer
trampa) y predice el pliegue que dejó fuera. Las fotos de inferencia/<fruta>_test no están en data_v2_512.

Datos: Algorithm/data_v2_512 = data_v2 sin copias aug_* y con el lado mayor ≤ 512 px (las fotos de banano
medían ~2500 px y decodificarlas en cada época era el cuello de botella).

Uso:
  python cv.py --fruta banano --modelo efficientnet_v2_s --opt adamw --lr 3e-4 --epocas 40 --nombre A2 --gpu 0
  python cv.py ... --final      (la configuración elegida, con todos los datos -> inferencia/pesos/<fruta>_<modelo>.pth)
Salida: resultados_cv.csv (una fila por configuración) y oof/<fruta>__<nombre>.npz (probabilidades OOF).
"""
import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent.parent
sys.path.insert(0, str(RAIZ / "Algorithm" / "codes"))
sys.path.insert(0, str(AQUI.parent))
import efficenet as base       # noqa: E402
import models                  # noqa: E402
from train import solo_fruta   # noqa: E402


class EnMemoria(torch.utils.data.Dataset):
  """Las imágenes (≤512 px) se decodifican una sola vez; en Windows lanzar workers por pliegue costaba ~1 min."""
  def __init__(self, imgs, samples, tf): self.imgs, self.samples, self.tf = imgs, samples, tf
  def __len__(self): return len(self.samples)
  def __getitem__(self, i): return self.tf(self.imgs[i]), self.samples[i][1]


def cargadores(a, ds_tr, ds_ev, tr, te):
  kw = dict(num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
  sampler = None
  if a.balance == "muestreo":        # cada lote ~equilibrado entre clases (con reemplazo)
    y = np.array([ds_tr.samples[i][1] for i in tr])
    w = 1.0 / np.bincount(y)[y]
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True)
  ld_tr = DataLoader(Subset(ds_tr, tr), batch_size=a.batch, shuffle=sampler is None, sampler=sampler,
                     drop_last=len(tr) > a.batch, **kw)
  ld_te = DataLoader(Subset(ds_ev, te), batch_size=64, **kw)
  return ld_tr, ld_te


def programa(opt, a, pasos):
  """lr por paso: calentamiento lineal y luego coseno (o escalones al 50 % y 75 %)."""
  calor = a.warmup * pasos // a.epocas
  def f(t):
    if t < calor:
      return (t + 1) / calor
    if a.sched == "cosine":
      return 0.5 * (1 + math.cos(math.pi * (t - calor) / max(1, pasos - calor)))
    return 0.1 ** ((t >= 0.5 * pasos) + (t >= 0.75 * pasos))
  return torch.optim.lr_scheduler.LambdaLR(opt, f)


@torch.no_grad()
def evaluar(model, loader, device):
  """(F1 macro, pérdida media sin pesos) en un conjunto, sin TTA."""
  ys, ps, perdida = [], [], 0.0
  with torch.autocast("cuda"):
    for x, y in loader:
      logits = model(x.to(device)).float()
      perdida += torch.nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
      ys += y.tolist(); ps += logits.argmax(1).tolist()
  return f1_score(ys, ps, average="macro"), perdida / max(1, len(ys))


def un_pliegue(a, ds_tr, ds_ev, tr, te, n, device, grupos):
  y_all = np.array([s[1] for s in ds_tr.samples])
  if a.fraccion < 1:          # curva de aprendizaje: 1, 2 o 3 cuartos de las fotos de entrenamiento del pliegue
    cuartos = list(StratifiedGroupKFold(4, shuffle=True, random_state=a.seed).split(tr, y_all[tr], grupos[tr]))
    tr = np.sort(np.concatenate([tr[c[1]] for c in cuartos[:round(4 * a.fraccion)]]))
  if a.max_mayoritaria:       # menos recortes de la clase mayoritaria en el entrenamiento (la prueba del pliegue no cambia)
    may = np.bincount(y_all[tr]).argmax()
    idx_may = tr[y_all[tr] == may]
    if len(idx_may) > a.max_mayoritaria:
      quedan = np.random.default_rng(a.seed).choice(idx_may, a.max_mayoritaria, replace=False)
      tr = np.sort(np.concatenate([tr[y_all[tr] != may], quedan]))
  iv = np.array([], dtype=int)
  if a.parada:                # validación interna (~15 % de las fotos de entrenamiento) para la parada temprana
    t_i, v_i = next(StratifiedGroupKFold(7, shuffle=True, random_state=a.seed).split(tr, y_all[tr], grupos[tr]))
    tr, iv = tr[t_i], tr[v_i]
  model, cabeza = models.construir(a.modelo, n, pretrained=True)
  model = model.to(device)
  y_tr = np.array([ds_tr.samples[i][1] for i in tr])
  pesos = torch.ones(n, device=device)
  if a.balance == "peso":
    pesos = torch.tensor(len(y_tr) / (n * np.bincount(y_tr, minlength=n)), dtype=torch.float, device=device)

  def loss_fn(logits, y):
    """CE con peso por la clase VERDADERA de cada muestra y label smoothing. nn.CrossEntropyLoss(weight, label_smoothing)
    pondera también el término de suavizado por clase y empuja todo hacia la clase rara (banano B2: F1 0.18).
    Con ls=0 es idéntica a nn.CrossEntropyLoss(weight=pesos)."""
    lp = logits.float().log_softmax(1)
    l = -(1 - a.ls) * lp.gather(1, y[:, None])[:, 0] - a.ls * lp.mean(1)
    w = pesos[y]
    return (w * l).sum() / w.sum()
  de_cabeza = {id(p) for p in cabeza.parameters()}  # la cabeza nueva puede ir con lr mayor que el backbone preentrenado
  params = [g for g in ({"params": [p for p in model.parameters() if p.requires_grad and id(p) not in de_cabeza]},
                        {"params": list(cabeza.parameters()), "lr": a.lr * a.lr_cabeza}) if g["params"]]
  if a.opt == "adamw":
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
  else:
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, nesterov=True, weight_decay=a.wd)
  ld_tr, ld_te = cargadores(a, ds_tr, ds_ev, tr, te)
  ld_iv = DataLoader(Subset(ds_ev, iv), batch_size=64) if len(iv) else None
  if a.sched == "plateau":    # lr constante hasta que el F1 de la validación interna se estanca; luego ×0.3
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.3, patience=a.paciencia_lr)
  else:
    sched = programa(opt, a, a.epocas * len(ld_tr))
  scaler = torch.amp.GradScaler("cuda")
  mejor, estado, ep_mejor, sin_mejora = (-1.0, 0.0), None, a.epocas, 0
  for ep in range(a.epocas):
    model.train()
    for x, y in ld_tr:
      x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
      with torch.autocast("cuda"):
        loss = loss_fn(model(x), y)
      opt.zero_grad(set_to_none=True)
      scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
      if a.sched != "plateau":
        sched.step()
    if ld_iv is not None:     # parada temprana: se guarda la época con mejor F1 interno (empate: menor pérdida)
      model.eval()
      f1v, lossv = evaluar(model, ld_iv, device)
      if (f1v, -lossv) > mejor:
        mejor, ep_mejor, sin_mejora = (f1v, -lossv), ep + 1, 0
        estado = {k: v.detach().clone() for k, v in model.state_dict().items()}
      else:
        sin_mejora += 1
      if a.sched == "plateau":
        sched.step(f1v)
      if sin_mejora >= a.parada:
        break
  if estado is not None:
    model.load_state_dict(estado)
  model.eval()
  if not len(te):                                          # --final: no hay pliegue que predecir
    return None, model, ep_mejor
  out = []
  with torch.no_grad(), torch.autocast("cuda"):
    for x, _ in ld_te:
      x = x.to(device)
      out.append(torch.stack([model(v).float().softmax(1) for v in (x, x.flip(3), x.flip(2))]).cpu().numpy())
  return np.concatenate(out, axis=1), model, ep_mejor      # (3 vistas, n_te, clases)


def main(a):
  base.fijar_semilla(a.seed)
  torch.set_num_threads(2)                     # dos procesos (uno por GPU) con 8 hilos cada uno saturaban la CPU
  device = torch.device(f"cuda:{a.gpu}")
  tf_tr, tf_ev = base.construir_transforms(a.im_res)
  if a.aug == "none":
    tf_tr = tf_ev
  elif a.aug == "fuerte":
    tf_tr.transforms.insert(len(tf_tr.transforms) - 2, transforms.TrivialAugmentWide())
  ds = solo_fruta(base.ImageFolderSinVacias(a.data), a.fruta)
  n_real = len(ds.samples)
  if a.extra:   # recortes sintéticos: se suman al entrenamiento de CADA pliegue y nunca se evalúan
    ex = base.ImageFolderSinVacias(a.extra)
    extra = [(p, ds.class_to_idx[ex.classes[c]]) for p, c in ex.samples
             if ex.classes[c] in ds.class_to_idx and (not a.extra_clases or ex.classes[c] in a.extra_clases.split(","))]
    if a.max_extra:           # como mucho N por clase, al azar (misma semilla -> mismos recortes)
      rng, por_clase = np.random.default_rng(a.seed), {}
      for s in extra:
        por_clase.setdefault(s[1], []).append(s)
      extra = [xs[i] for xs in por_clase.values() for i in rng.permutation(len(xs))[:a.max_extra]]
    ds.samples += extra
    print(f"extra: {len(ds.samples) - n_real} recortes sintéticos solo para entrenar", flush=True)
  lado = int(a.im_res * 1.15)                 # = Resize de la evaluación: reducir antes no pierde nada y acelera el aumento
  imgs = []
  for p, _ in ds.samples:
    im = Image.open(p).convert("RGB")
    if min(im.size) > lado:
      im = im.resize((round(im.width * lado / min(im.size)), round(im.height * lado / min(im.size))), Image.LANCZOS)
    imgs.append(im)
  ds_tr, ds_ev = EnMemoria(imgs, ds.samples, tf_tr), EnMemoria(imgs, ds.samples, tf_ev)
  ds_tr.classes = ds.classes
  y = np.array([c for _, c in ds_tr.samples])
  grupos = np.array([base.llave_de_grupo(Path(p).name, "fruto") for p, _ in ds_tr.samples])
  n = len(ds_tr.classes)

  if a.final:                                  # la configuración ya elegida, entrenada con TODOS los datos
    _, model, _ = un_pliegue(a, ds_tr, ds_ev, np.arange(len(y)), [], n, device, grupos)
    destino = RAIZ / "inferencia" / "pesos" / f"{a.fruta}_{a.modelo}.pth"
    torch.save({"model_state_dict": model.state_dict(), "arquitectura": a.modelo, "clases": ds_tr.classes,
                "img_size": a.im_res, "config": json.dumps(vars(a))}, destino)
    print("pesos finales:", destino)
    return

  extra = np.arange(n_real, len(y))
  y, grupos_r = y[:n_real], grupos[:n_real]    # la evaluación (OOF) es solo sobre fotos reales
  P = np.zeros((3, len(y), n), dtype=np.float32)
  pliegue = np.zeros(len(y), dtype=int)
  t0, epocas_usadas = time.time(), []
  kf = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
  for k, (tr, te) in enumerate(kf.split(np.zeros(len(y)), y, grupos_r)):
    tr = np.concatenate([tr, extra])
    base.fijar_semilla(a.seed + k)
    P[:, te], modelo, ep = un_pliegue(a, ds_tr, ds_ev, tr, te, n, device, grupos)
    del modelo; torch.cuda.empty_cache()       # si no, el modelo del pliegue anterior sigue en la GPU (DINOv2-L: sin memoria en el 2.º)
    pliegue[te] = k; epocas_usadas.append(ep)
    print(f"  pliegue {k + 1}/{a.folds}: F1 {f1_score(y[te], P[:, te].mean(0).argmax(1), average='macro'):.3f}"
          f"  época {ep}  ({(time.time() - t0) / 60:.1f} min)", flush=True)

  pred, pred1 = P.mean(0).argmax(1), P[0].argmax(1)
  f1s = [f1_score(y[pliegue == k], pred[pliegue == k], average="macro") for k in range(a.folds)]
  rec = recall_score(y, pred, average=None)
  fila = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "fruta": a.fruta, "nombre": a.nombre, "modelo": a.modelo,
          "f1_oof": round(f1_score(y, pred, average="macro"), 4), "f1_oof_sin_tta": round(f1_score(y, pred1, average="macro"), 4),
          "exactitud_oof": round(float((pred == y).mean()), 4), "f1_pliegues": f"{np.mean(f1s):.3f}±{np.std(f1s):.3f}",
          "recall_por_clase": json.dumps({c: round(float(r), 3) for c, r in zip(ds_tr.classes, rec)}),
          "minutos": round((time.time() - t0) / 60, 1),
          "config": json.dumps({**{k: v for k, v in vars(a).items() if k not in ("gpu", "workers", "data", "nombre", "fruta", "modelo")},
                                "epocas_usadas": epocas_usadas})}
  print(json.dumps(fila, ensure_ascii=False, indent=1))
  (AQUI / "oof").mkdir(exist_ok=True)
  np.savez(AQUI / "oof" / f"{a.fruta}__{a.nombre}.npz", P=P, y=y, pliegue=pliegue, clases=ds_tr.classes,
           nombres=[Path(p).name for p, _ in ds_tr.samples[:n_real]])
  ruta = AQUI / "resultados_cv.csv"
  nuevo = not ruta.exists()
  with open(ruta, "a", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(fila))
    if nuevo:
      w.writeheader()
    w.writerow(fila)


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--fruta", required=True)
  p.add_argument("--modelo", default="efficientnet_v2_s")
  p.add_argument("--nombre", required=True, help="identificador de la configuración")
  p.add_argument("--data", default=str(RAIZ / "Algorithm" / "data_v2_512"))
  p.add_argument("--extra", default="", help="carpeta <clase>/*.png con recortes sintéticos, solo para entrenar")
  p.add_argument("--extra_clases", default="", help="solo estas clases de --extra, separadas por coma (vacío = todas)")
  p.add_argument("--max_extra", type=int, default=0, help="como mucho N recortes de --extra por clase (0 = todos)")
  p.add_argument("--opt", choices=["sgd", "adamw"], default="sgd")
  p.add_argument("--lr", type=float, default=0.01)
  p.add_argument("--wd", type=float, default=5e-4)
  p.add_argument("--lr_cabeza", type=float, default=1.0, help="lr de la cabeza = lr × este factor (DINOv2 afinado: 10)")
  p.add_argument("--sched", choices=["cosine", "escalones", "plateau"], default="cosine",
                 help="plateau: lr constante, ×0.3 cuando el F1 interno se estanca 3 épocas (requiere --parada)")
  p.add_argument("--parada", type=int, default=0, help="parada temprana: épocas sin mejora en la validación interna (0 = sin parada)")
  p.add_argument("--paciencia_lr", type=int, default=3, help="--sched plateau: épocas estancadas antes de bajar el lr")
  p.add_argument("--max_mayoritaria", type=int, default=0, help="dejar solo N recortes de la clase mayoritaria en el entrenamiento (0 = todos)")
  p.add_argument("--fraccion", type=float, default=1.0, choices=[0.25, 0.5, 0.75, 1.0], help="parte de las fotos de entrenamiento (curva de aprendizaje)")
  p.add_argument("--warmup", type=int, default=2, help="épocas de calentamiento lineal")
  p.add_argument("--epocas", type=int, default=40)
  p.add_argument("--batch", type=int, default=32)
  p.add_argument("--im_res", type=int, default=224)
  p.add_argument("--aug", choices=["none", "base", "fuerte"], default="fuerte")
  p.add_argument("--ls", type=float, default=0.0, help="label smoothing")
  p.add_argument("--balance", choices=["peso", "muestreo", "ninguno"], default="peso")
  p.add_argument("--folds", type=int, default=5)
  p.add_argument("--final", action="store_true", help="entrenar con todos los datos y guardar en inferencia/pesos/")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--gpu", type=int, default=0)
  p.add_argument("--workers", type=int, default=3, help="procesos de aumento de datos (0: todo en el principal)")
  main(p.parse_args())
