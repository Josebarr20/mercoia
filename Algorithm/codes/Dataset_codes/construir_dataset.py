"""Construye el dataset de entrenamiento desde etiquetas.csv (la fuente de verdad), en Algorithm/<salida>/<clase>/,
y aparta un conjunto de prueba final, solo para inferencia, en inferencia/<fruta>_test/.

Clases de entrenamiento (decididas con el usuario el 2026-10-21):
  Mora:   mora_sana / mora_antracnosis / mora_moho_gris (botritis = moho gris)
  Piña:   pina_sana / pina_enferma (pudrición, phytophthora, fusarium y daño externo)
  Banano: banano_sano / banano_enfermo (trips, phytophthora, fusarium)
Las demás etiquetas (*_descartado, pina_corte_interno) no entrenan.

Prueba final: se reservan FOTOS completas (ningún recorte de una foto reservada entra al entrenamiento, ni a su
validación ni a su prueba interna). Por cada clase de enfermedad se toman fotos al azar, empezando por las que
tienen menos recortes de esa clase, hasta juntar ~--frac de sus recortes (mínimo 3); de la clase sana se toman
hasta --max_sanas recortes, máximo 3 por foto. Con la misma semilla y las mismas etiquetas la reserva es la misma.

Copias aug_* (generar_augmentacion.py, --factor por original) solo en las clases con menos de la mitad de
imágenes que la mayoritaria.

Uso:  python construir_dataset.py [--salida data_v2] [--frutas Moras Pinas Bananos] [--frac 0.10] [--max_sanas 30]
"""
import argparse
import csv
import importlib.util
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
SEGM, CSV = RAIZ / "dataset_segm", AQUI / "data" / "etiquetas.csv"
MAPA = {  # carpeta de dataset_segm -> {clase en etiquetas.csv: clase de entrenamiento}
  "Moras": {"mora_sana": "mora_sana", "mora_antracnosis": "mora_antracnosis", "mora_moho_gris": "mora_moho_gris",
            "mora_botritis": "mora_moho_gris"},
  "Pinas": {"pina_sana": "pina_sana", "pina_pudricion": "pina_enferma", "pina_phytophthora": "pina_enferma",
            "pina_fusarium": "pina_enferma", "pina_dano_externo": "pina_enferma"},
  "Bananos": {"banano_sano": "banano_sano", "banano_trips": "banano_enfermo", "banano_phytophthora": "banano_enfermo",
              "banano_fusarium": "banano_enfermo"},
}
CORTO = {"Moras": "mora", "Pinas": "pina", "Bananos": "banano"}


def reservar(recs, frac, max_sanas, seed):
  """recs: [(objeto, clase_entrenamiento, foto)]. -> (fotos reservadas, recortes que van a la prueba final)."""
  rng = random.Random(seed)
  por_clase = Counter(c for _, c, _ in recs)
  sana = por_clase.most_common(1)[0][0]
  de_foto = defaultdict(list)
  for r in recs:
    de_foto[r[2]].append(r)
  fotos, prueba = set(), []
  for clase in sorted((c for c in por_clase if c != sana), key=lambda c: por_clase[c]):
    meta = max(3, round(frac * por_clase[clase]))
    tengo = sum(1 for f in fotos for r in de_foto[f] if r[1] == clase)
    candidatas = sorted({f for _, c, f in recs if c == clase} - fotos)
    rng.shuffle(candidatas)
    candidatas.sort(key=lambda f: sum(r[1] == clase for r in de_foto[f]))   # primero las de pocos recortes
    for f in candidatas:
      if tengo >= meta:
        break
      fotos.add(f); tengo += sum(r[1] == clase for r in de_foto[f])
  for f in sorted(fotos):                             # enfermos: todos los recortes de las fotos reservadas
    prueba += [r for r in de_foto[f] if r[1] != sana]
  meta = min(max_sanas, max(3, round(frac * por_clase[sana])))
  # fotos nuevas solo si tienen únicamente sanos: un enfermo de esa foto quedaría fuera del entrenamiento y de la prueba
  candidatas = sorted(f for f in {f for _, c, f in recs if c == sana} - fotos if all(r[1] == sana for r in de_foto[f]))
  rng.shuffle(candidatas)
  orden = sorted(fotos) + candidatas                  # primero los sanos de las fotos ya reservadas
  sanas = []
  for f in orden:
    if len(sanas) >= meta:
      break
    tomar = sorted(r for r in de_foto[f] if r[1] == sana)[:min(3, meta - len(sanas))]
    if tomar:
      fotos.add(f); sanas += tomar
  return fotos, prueba + sanas


def main(args):
  spec = importlib.util.spec_from_file_location("ga", AQUI / "generar_augmentacion.py")
  ga = importlib.util.module_from_spec(spec); spec.loader.exec_module(ga)
  sys.path.insert(0, str(AQUI.parent))
  from efficenet import llave_de_grupo                # la misma noción de "foto" que usa la partición de train.py
  salida = AQUI.parents[1] / args.salida
  filas = list(csv.DictReader(open(CSV, encoding="utf-8")))
  registro = []
  for fruta, mapa in MAPA.items():
    if args.frutas and fruta not in args.frutas:
      continue
    recs, faltan = [], []
    for r in filas:
      if r["fruta"] != fruta or r["clase"] not in mapa:
        continue
      if not (SEGM / r["objeto"]).exists():
        faltan.append(r["objeto"]); continue
      nombre = Path(r["objeto"]).name
      recs.append((r["objeto"], mapa[r["clase"]], llave_de_grupo(nombre, "fruto")))
    original = {r["objeto"]: r["clase"] for r in filas}
    fotos, prueba = reservar(recs, args.frac, args.max_sanas, args.seed)

    # prueba final para inferencia.py: recortes + etiquetas.csv (imagen, clase, clase_detallada)
    dir_prueba = RAIZ / "inferencia" / f"{CORTO[fruta]}_test"
    shutil.rmtree(dir_prueba, ignore_errors=True); dir_prueba.mkdir(parents=True)
    for obj, _, _ in prueba:
      shutil.copy2(SEGM / obj, dir_prueba / Path(obj).name)
    with open(dir_prueba / "etiquetas.csv", "w", newline="", encoding="utf-8") as fh:
      w = csv.writer(fh); w.writerow(["imagen", "clase", "clase_detallada"])
      w.writerows(sorted((Path(o).name, c, original[o]) for o, c, _ in prueba))
    registro += [(fruta, f) for f in sorted(fotos)]

    # dataset de entrenamiento: todo lo demás (ningún recorte de una foto reservada)
    for c in set(mapa.values()):                       # se reconstruye desde cero: la verdad es el CSV, no la carpeta
      shutil.rmtree(salida / c, ignore_errors=True); (salida / c).mkdir(parents=True)
    conteo = Counter()
    for obj, c, f in recs:
      if f not in fotos:
        shutil.copy2(SEGM / obj, salida / c / Path(obj).name); conteo[c] += 1
    mayor = max(conteo.values())
    print(f"\n{fruta}: prueba final {len(prueba)} recortes de {len(fotos)} fotos -> {dict(Counter(c for _, c, _ in prueba))}")
    for c, n in sorted(conteo.items()):
      aug = ga.generar_augmentaciones(salida / c, args.factor) if n < mayor / 2 else 0
      print(f"  {c}: {n} originales + {aug} aug")
    if faltan:
      print(f"  {len(faltan)} etiquetas sin archivo en dataset_segm (omitidas), p. ej. {faltan[:3]}")
  with open(AQUI / "data" / f"reserva_prueba_{args.salida}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["fruta", "foto"]); w.writerows(registro)
  print("\ndataset en", salida, "| prueba final en", RAIZ / "inferencia")


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--salida", default="data_v2", help="carpeta dentro de Algorithm/")
  p.add_argument("--factor", type=int, default=5)
  p.add_argument("--frutas", nargs="+", choices=list(MAPA), help="reconstruir solo estas (las demás no se tocan)")
  p.add_argument("--frac", type=float, default=0.10, help="fracción de cada clase de enfermedad para la prueba final")
  p.add_argument("--max_sanas", type=int, default=30, help="recortes sanos en la prueba final")
  p.add_argument("--seed", type=int, default=42)
  main(p.parse_args())
