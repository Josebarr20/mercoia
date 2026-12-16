"""Sobre las predicciones fuera de pliegue (oof/<fruta>__*.npz) de cv.py:
  1. tabla de configuraciones por F1 OOF,
  2. umbral / desplazamiento de las clases enfermas ajustado por pliegues cruzados (se ajusta en 4 pliegues y se
     aplica al 5.º, así el F1 no queda inflado),
  3. ensamble: promedio de las k mejores configuraciones (elegidas con el mismo OOF: ligeramente optimista),
  4. imágenes que casi todas las configuraciones fallan -> candidatas a etiqueta equivocada (hoja de contacto).

Uso:  python analizar.py --fruta banano
Salida: en pantalla, revisar_<fruta>.png y dudosas_<fruta>.csv (para revision_sesion.py dudosas)
"""
import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score, recall_score

AQUI = Path(__file__).resolve().parent
DATA = AQUI.parent.parent / "Algorithm" / "data_v2_512"


def f1(y, p):
  return f1_score(y, p, average="macro")


def desplazar(lp, off):
  return (lp + off).argmax(1)


def mejor_off(lp, y, sana):
  enf = [c for c in range(lp.shape[1]) if c != sana]
  mejor = (-1, None)
  for d in itertools.product(np.arange(-2, 4.01, 0.25), repeat=len(enf)):
    off = np.zeros(lp.shape[1]); off[enf] = d
    mejor = max(mejor, (f1(y, desplazar(lp, off)), -np.abs(d).sum(), tuple(off)), key=lambda t: t[:2])
  return np.array(mejor[2])


def cruzado(P, y, pliegue, sana):
  """Desplazamiento ajustado en los otros pliegues y aplicado a cada pliegue."""
  lp, pred = np.log(P + 1e-9), np.zeros(len(y), dtype=int)
  for k in np.unique(pliegue):
    off = mejor_off(lp[pliegue != k], y[pliegue != k], sana)
    pred[pliegue == k] = desplazar(lp[pliegue == k], off)
  return pred


def main(a):
  runs = {}
  for f in sorted((AQUI / "oof").glob(f"{a.fruta}__*.npz")):
    d = np.load(f)
    runs[f.stem.split("__")[1]] = d["P"].mean(0)
    y, pliegue, clases, nombres = d["y"], d["pliegue"], list(d["clases"]), list(d["nombres"])
  sana = next(i for i, c in enumerate(clases) if c.endswith(("sana", "sano")))
  orden = sorted(runs, key=lambda r: -f1(y, runs[r].argmax(1)))
  rec = lambda p: " ".join(f"{c.split('_', 1)[1]} {r:.2f}" for c, r in zip(clases, recall_score(y, p, average=None)))

  print(f"{a.fruta}: {len(y)} imágenes {dict(zip(clases, np.bincount(y)))}\n")
  print(f"{'config':8s} {'F1 OOF':>7s} {'+umbral':>8s}   recall por clase (con umbral)")
  for r in orden:
    pc = cruzado(runs[r], y, pliegue, sana)
    print(f"{r:8s} {f1(y, runs[r].argmax(1)):7.3f} {f1(y, pc):8.3f}   {rec(pc)}")
  for k in (3, 5):
    Pe = np.mean([runs[r] for r in orden[:k]], axis=0)
    pc = cruzado(Pe, y, pliegue, sana)
    print(f"ensamble top-{k} ({', '.join(orden[:k])}): F1 {f1(y, Pe.argmax(1)):.3f} | +umbral {f1(y, pc):.3f} | {rec(pc)}")

  # imágenes que fallan casi todas las configuraciones razonables (se excluyen las que colapsaron)
  buenas = [r for r in orden if f1(y, runs[r].argmax(1)) > 0.5]
  fallos = np.mean([runs[r].argmax(1) != y for r in buenas], axis=0)
  dudosas = np.where(fallos >= a.umbral_fallo)[0]
  dudosas = dudosas[np.argsort(-fallos[dudosas])]
  print(f"\n{len(dudosas)} imágenes fallan en ≥{a.umbral_fallo:.0%} de {len(buenas)} configuraciones:",
        dict(zip(clases, np.bincount(y[dudosas], minlength=len(clases)))))
  if len(dudosas):
    Pm = np.mean([runs[r] for r in buenas], axis=0)
    with open(AQUI / f"dudosas_{a.fruta}.csv", "w", newline="", encoding="utf-8") as fh:   # para revision_sesion.py dudosas
      fh.write("imagen,clase,prediccion,fallo\n")
      for i in dudosas:
        fh.write(f"{nombres[i]},{clases[y[i]]},{clases[Pm[i].argmax()]},{fallos[i]:.2f}\n")
    cols = 8; filas = (len(dudosas) + cols - 1) // cols
    fig, axs = plt.subplots(filas, cols, figsize=(2.0 * cols, 2.35 * filas), squeeze=False)
    for ax in axs.flat:
      ax.axis("off")
    for ax, i in zip(axs.flat, dudosas):
      im = Image.open(DATA / clases[y[i]] / nombres[i]).convert("RGB"); im.thumbnail((256, 256)); ax.imshow(im)
      ax.set_title(f"{nombres[i][:-4]}\netiqueta: {clases[y[i]].split('_', 1)[1]}\nla red dice: {clases[Pm[i].argmax()].split('_', 1)[1]}"
                   f" ({fallos[i]:.0%})", fontsize=6.5, color="#b2182b" if y[i] != sana else "#1b5e20")
    fig.tight_layout(); fig.savefig(AQUI / f"revisar_{a.fruta}.png", dpi=150, facecolor="white"); plt.close(fig)
    print("hoja de contacto:", AQUI / f"revisar_{a.fruta}.png")


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--fruta", default="banano")
  p.add_argument("--umbral_fallo", type=float, default=0.8)
  main(p.parse_args())
