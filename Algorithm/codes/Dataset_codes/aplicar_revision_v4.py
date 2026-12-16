"""Segunda revisión de mora (10-dic-2026) con el criterio del usuario de oct-2026:
drupas secas/pardas -> antracnosis; capa gris/blanquecina -> moho gris; inmaduras, negras brillantes, drupa blanca -> sana.
Revisa todas las enfermas/excluidas de la 1.ª revisión y las 96 sanas que los modelos más señalan (láminas sin la predicción).
Parte de revision_mora_2026-12-09.csv y data_v3_512 -> revision_mora_2026-12-10.csv y data_v4_512 (enlaces duros)."""
import csv, os, shutil
from pathlib import Path

AQUI = Path(__file__).parent
ALG = AQUI.parents[1]
V3, V4 = ALG / "data_v3_512", ALG / "data_v4_512"
ANT, NUEVA = AQUI / "data" / "revision_mora_2026-12-09.csv", AQUI / "data" / "revision_mora_2026-12-10.csv"

A, M, S, X = "mora_antracnosis", "mora_moho_gris", "mora_sana", "excluir"
CAMBIOS = {   # nombre original -> (decisión, motivo)
  "Mora_Aug_30_10_07.png": (M, "2.ª rev: capa gris/blanquecina bajo el cáliz"),
  "Mora_May_13_227_16.png": (A, "2.ª rev: mora seca parda (criterio oct: secas/pardas -> antracnosis)"),
  "Mora_May_13_232_09.png": (X, "2.ª rev: momificada gris-parda, ni gris ni parda clara"),
  "Mora_Aug_30_20_10.png": (X, "2.ª rev: drupas opacas, parece madurando"),
  "Mora_Jul_13_141_01.png": (A, "2.ª rev: drupas secas a un lado"),
  "Mora_May_13_135_09.png": (A, "2.ª rev: drupas oscuras secas y arrugadas"),
  "Mora_Aug_30_13_29.png": (S, "2.ª rev: drupas normales, solo el cáliz seco"),
  "Mora_Jul_13_141_00.png": (S, "2.ª rev: negra brillante"),
  "Mora_Jul_13_151_30.png": (S, "2.ª rev: inmadura pálida"),
  "mora1.png": (A, "2.ª rev: mora momificada seca (estaba como sana)"),
}
EXCLUIR_SANAS = {   # sanas que no se pueden juzgar
  "borrosa u oscura: no se ve": ["Mora_Jul_14_3_38.png", "Mora_Jul_13_125_06.png", "Mora_Jul_13_125_00.png", "Mora_Jul_13_111_09.png",
                                 "Mora_Jul_13_125_02.png", "Mora_Jul_13_125_04.png", "Mora_Jul_13_12_37.png", "Mora_Jul_13_125_07.png"],
  "casi solo cáliz": ["Mora_May_13_149_07.png", "Mora_Jul_13_135_19.png", "Mora_Jul_13_121_20.png", "Mora_Jul_13_119_06.png"],
  "seca o arrugada dudosa": ["Mora_Jul_13_137_13.png", "Mora_May_13_146_06.png", "Mora_May_13_144_02.png", "Mora_May_13_87_08.png"],
  "mancha dudosa": ["Mora_May_13_194_03.png", "Mora_May_13_145_00.png"],
}


def main():
  filas = list(csv.DictReader(open(ANT, encoding="utf-8-sig")))
  por_nombre = {r["imagen"]: r for r in filas}
  for n, (dec, mot) in CAMBIOS.items():
    if n in por_nombre:
      por_nombre[n].update(decision=dec, motivo=mot)
    else:
      filas.append(por_nombre.setdefault(n, {"imagen": n, "clase_original": S, "decision": dec, "nuevo_nombre": n, "motivo": mot}))
  for mot, ns in EXCLUIR_SANAS.items():
    for n in ns:
      if n not in por_nombre:
        filas.append(por_nombre.setdefault(n, {"imagen": n, "clase_original": S, "decision": X, "nuevo_nombre": n, "motivo": "2.ª rev: " + mot}))
  with open(NUEVA, "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=["imagen", "clase_original", "decision", "nuevo_nombre", "motivo"]); w.writeheader(); w.writerows(filas)

  original = {r["nuevo_nombre"]: r["imagen"] for r in filas}
  if V4.exists():
    shutil.rmtree(V4)
  cuenta = {}
  for f in V3.glob("*/*.png"):
    r = por_nombre.get(original.get(f.name, f.name))
    clase = r["decision"] if r else f.parent.name
    if clase == X:
      continue
    (V4 / clase).mkdir(parents=True, exist_ok=True)
    os.link(f, V4 / clase / f.name)
    cuenta[clase] = cuenta.get(clase, 0) + 1
  hechos = {f.name for f in V4.glob("*/*.png")}
  for r in filas:   # excluidas en la 1.ª revisión que ahora vuelven: no están en data_v3, se toman de data_v2
    if r["decision"] != X and r["nuevo_nombre"] not in hechos:
      f = next((ALG / "data_v2_512").glob(f"mora_*/{r['imagen']}"))
      os.link(f, V4 / r["decision"] / r["nuevo_nombre"])
      cuenta[r["decision"]] += 1
  print(dict(sorted(cuenta.items())))


if __name__ == "__main__":
  main()
