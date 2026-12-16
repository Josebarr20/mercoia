"""F1 macro OOF de ensambles (promedio de probabilidades) de corridas de cv.py, sobre las imágenes comunes.
Uso: python ensamble.py mora A2 F2 [R1 ...]   -> cada corrida sola y el ensamble de todas; con --pares, además todos los pares."""
import sys, itertools, numpy as np
from sklearn.metrics import f1_score
fruta, ks = sys.argv[1], [k for k in sys.argv[2:] if not k.startswith("--")]
d = {k: np.load(f"oof/{fruta}__{k}.npz", allow_pickle=True) for k in ks}
ref = d[ks[-1]]; comunes = set.intersection(*(set(d[k]["nombres"]) for k in ks))
m = np.array([n in comunes for n in ref["nombres"]]); nom, y, pl = ref["nombres"][m], ref["y"][m], ref["pliegue"][m]
P = {k: d[k]["P"].mean(0)[[{n: i for i, n in enumerate(d[k]["nombres"])}[n] for n in nom]] for k in ks}
print(f"{len(y)} imágenes comunes, por clase {np.bincount(y).tolist()} {list(ref['clases'])}")
def linea(c):
    pr = np.mean([P[k] for k in c], 0).argmax(1)
    fp = " ".join(f"{f1_score(y[pl == i], pr[pl == i], average='macro'):.2f}" for i in np.unique(pl))
    ac = " ".join(f"{((pr == j) & (y == j)).sum()}/{(y == j).sum()}" for j in range(len(ref["clases"])))
    print(f"{'+'.join(c):14s} F1 {f1_score(y, pr, average='macro'):.4f} | pliegues {fp} | aciertos {ac}")
for k in ks: linea([k])
for c in (itertools.combinations(ks, 2) if "--pares" in sys.argv else []): linea(c)
if len(ks) > 2 or "--pares" not in sys.argv and len(ks) == 2: linea(ks)
