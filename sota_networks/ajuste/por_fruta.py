"""F1 por fruta de una corrida de cv.py con --fruta todas (un solo modelo para mora, piña y banano), para compararla
con las corridas por fruta de resultados_cv.csv.
  restringido: la app ya sabe qué fruta es, se elige entre las clases de esa fruta
  sin ayuda:   argmax sobre las 7 clases; si cae en otra fruta cuenta como error

Uso:  python por_fruta.py oof/todas__U1.npz [oof/todas__U2.npz ...]
"""
import sys

import numpy as np
from sklearn.metrics import f1_score, recall_score

for ruta in sys.argv[1:]:
  z = np.load(ruta)
  P, y, clases = z["P"].mean(0), z["y"], list(z["clases"])
  print(ruta)
  for f in ("mora", "pina", "banano"):
    ic = [i for i, c in enumerate(clases) if c.startswith(f + "_")]
    m = np.isin(y, ic)
    loc = {g: l for l, g in enumerate(ic)}
    yf = np.array([loc[v] for v in y[m]])
    restr = P[m][:, ic].argmax(1)
    libre = np.array([loc.get(v, -1) for v in P[m].argmax(1)])
    lab = range(len(ic))
    rec = {clases[g]: round(float(r), 3) for g, r in zip(ic, recall_score(yf, restr, average=None, labels=lab))}
    print(f"  {f:6s} F1 restringido {f1_score(yf, restr, average='macro', labels=lab):.4f}   "
          f"sin ayuda {f1_score(yf, libre, average='macro', labels=lab):.4f}   "
          f"otra fruta {np.mean(libre == -1):.1%}   recall {rec}")
