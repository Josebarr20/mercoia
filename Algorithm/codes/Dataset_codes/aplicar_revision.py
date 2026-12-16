"""Aplica la revisión visual de las moras enfermas (2026-12-09) y arma Algorithm/data_v3_512 a partir de data_v2_512.

data_v2_512 NO se toca: data_v3_512 se arma con enlaces duros (no ocupa espacio). La lista de decisiones queda en
data/revision_mora_2026-12-09.csv (imagen, clase_original, decision, motivo). decision = clase nueva o «excluir».
Además, las «moras_enfermas_*» son las mismas moras de la foto «Antracnosis_1» a mayor resolución: se renombran
Antracnosis_1_mask1NN para que caigan en el MISMO grupo de la validación cruzada (si no, una copia se entrena y la otra se evalúa).

Uso:  python aplicar_revision.py
"""
import csv, os, shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
ORIG, DEST = RAIZ / "Algorithm" / "data_v2_512", RAIZ / "Algorithm" / "data_v3_512"
CSV = Path(__file__).resolve().parent / "data" / "revision_mora_2026-12-09.csv"

S, X = "mora_sana", "excluir"
IGUAL_HERMANAS = "igual a las moras sanas de la misma foto, sin signos visibles"
MOHO = {   # las que no aparecen aquí se quedan como moho gris (signos visibles: polvo gris/blanco, pudrición, momificada)
    "Mora_Jul_13_127_00": (S, "mora negra brillante, sana"), "Mora_Jul_13_127_01": (S, "mora negra brillante, sana"),
    "Mora_Jul_13_141_02": (S, "mora negra madura, sin moho"), "Mora_Jul_13_141_04": (S, "mora negra madura, sin moho"),
    "Mora_Jul_13_141_17": (S, "mora negra madura, sin moho"), "Mora_Jul_13_141_18": (S, "mora negra madura, sin moho"),
    "Mora_Jul_13_151_34": (S, "drupas rojas brillantes, sana"), "Mora_Jul_13_155_07": (S, "mora negra madura, sin moho"),
    "Mora_May_13_26_00": (S, "mora roja brillante, sana"),
    **{k: (S, IGUAL_HERMANAS) for k in ["Mora_May_13_21_08", "Mora_May_13_242_12", "Mora_May_13_119_06", "Mora_May_13_50_03",
                                        "Mora_May_13_148_04", "Mora_May_13_135_01", "Mora_May_13_135_05", "Mora_May_13_144_02",
                                        "Mora_May_13_241_04", "Mora_May_13_232_05", "Mora_May_13_179_06", "Mora_May_13_145_00",
                                        "Mora_May_13_145_01", "Mora_May_13_145_03"]},
    "Mora_Jul_13_141_00": (X, "negra opaca y arrugada: dudosa"), "Mora_Jul_13_141_01": (X, "drupas secas a un lado: ¿antracnosis?"),
    "Mora_Jul_13_141_07": (X, "zona roja aguada: daño dudoso"), "Mora_Jul_13_151_30": (X, "pálida y blanda: ¿moho temprano?"),
    "Mora_Jul_13_151_35": (X, "cáliz seco tapa la mora: dudosa"), "Mora_Jul_13_151_37": (X, "parte opaca: dudosa"),
    "Mora_May_13_135_09": (X, "drupas oscuras marchitas: dudosa"), "Mora_May_13_144_03": (X, "borrosa: no se ve"),
}
ANTRACNOSIS = {
    "Mora_May_13_263_06": (S, IGUAL_HERMANAS), "Mora_May_13_19_08": (S, IGUAL_HERMANAS),
    "Mora_May_13_220_06": (X, "más oscura que las hermanas: dudosa"), "Mora_May_13_133_08": (X, "recorte del cáliz, no de la mora"),
    "Mora_May_13_87_11": (X, "oscura opaca como hermanas maduras: dudosa"), "Mora_Aug_30_13_29": (X, "drupas casi normales, cáliz seco"),
    "Mora_Jul_14_3_39": (X, "borrosa: no se ve"),
}
REVISION = {"mora_moho_gris": MOHO, "mora_antracnosis": ANTRACNOSIS}


def main():
    if DEST.exists():
        shutil.rmtree(DEST)   # solo enlaces duros: borrar la copia no toca data_v2_512
    filas = []
    for carpeta in sorted(p for p in ORIG.iterdir() if p.is_dir()):
        for f in sorted(carpeta.glob("*.png")):
            clase, nombre, motivo = carpeta.name, f.name, ""
            if clase in REVISION:
                clase, motivo = REVISION[clase].get(f.stem, (clase, "signos visibles, se mantiene"))
                if f.stem.startswith("moras_enfermas_"):
                    nombre = f"Antracnosis_1_mask1{f.stem.split('_')[-1]}.png"; motivo += "; misma foto que Antracnosis_1 (mismo grupo)"
                filas.append({"imagen": f.name, "clase_original": carpeta.name, "decision": clase, "nuevo_nombre": nombre, "motivo": motivo})
            if clase == X:
                continue
            (DEST / clase).mkdir(parents=True, exist_ok=True)
            os.link(f, DEST / clase / nombre)
    with open(CSV, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    for c in sorted(p.name for p in DEST.iterdir()):
        print(c, len(list((DEST / c).glob("*.png"))))
    print("decisiones ->", CSV)


if __name__ == "__main__":
    main()
