"""Califica corridas OOF de mora (viejas o nuevas) con las etiquetas REVISADAS (revision_mora_2026-12-09.csv):
quita las excluidas, usa la clase corregida y deja fuera la foto Antracnosis_1 (sus copias tenían fuga en la CV vieja).
Uso: python recalificar.py A2+F2 F2v3 A2s7+F2s7 F2v3+F2v3s7     (con «+» = ensamble promediando probabilidades)
     --rev=revision_mora_2026-12-10.csv  -> calificar con la 2.ª revisión (por defecto la del 9-dic)"""
import csv, re, sys, numpy as np
from sklearn.metrics import f1_score

C = ["mora_antracnosis", "mora_moho_gris", "mora_sana"]
REV = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--rev=")), "revision_mora_2026-12-09.csv")
rev = list(csv.DictReader(open(f"../../Algorithm/codes/Dataset_codes/data/{REV}", encoding="utf-8-sig")))
nuevo = {r["nuevo_nombre"]: r["imagen"] for r in rev}          # nombre en data_v3 -> nombre original
clase = {r["imagen"]: r["decision"] for r in rev}


def cargar(k):
  z = np.load(f"oof/mora__{k}.npz", allow_pickle=True)
  return {nuevo.get(n, n): (z["P"].mean(0)[i], C[z["y"][i]]) for i, n in enumerate(z["nombres"])}


combos = [c.split("+") for c in sys.argv[1:] if not c.startswith("--")]
d = {k: cargar(k) for c in combos for k in c}
nom = sorted(n for n in set.intersection(*(set(v) for v in d.values()))
             if clase.get(n) != "excluir" and not re.match(r"(Antracnosis_1|moras_enfermas)", n))
y = np.array([C.index(clase.get(n, next(iter(d.values()))[n][1])) for n in nom])
print(f"{len(nom)} imágenes, por clase {np.bincount(y)} (antracnosis, moho gris, sana)")
for c in combos:
  pr = np.mean([[d[k][n][0] for n in nom] for k in c], 0).argmax(1)
  ac = " ".join(f"{((pr == j) & (y == j)).sum()}/{(y == j).sum()}" for j in range(3))
  print(f"{'+'.join(c):22s} F1 {f1_score(y, pr, average='macro'):.4f} | aciertos {ac} | falsas alarmas en sanas {((pr != 2) & (y == 2)).sum()}")
