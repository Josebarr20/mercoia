"""Búsqueda por etapas con cv.py: cada etapa parte de la mejor configuración (F1 OOF) de la anterior.

  A  optimizador y lr          (EfficientNetV2-S, 224, aumento fuerte, pérdida ponderada, 40 épocas)
  B  balanceo, label smoothing, aumento, épocas
  C  resolución 384            (solo piña y banano: sus fotos son grandes; las de mora miden ~160 px)
  D  otras arquitecturas con la mejor receta (incluye dos preentrenadas en ImageNet-22k, vía timm)

Las frutas se reparten entre las GPU: cada GPU toma la siguiente fruta de la cola y corre sus etapas.
Las configuraciones ya presentes en resultados_cv.csv no se repiten (se puede relanzar tras un corte).
Uso:  python buscar.py --frutas mora banano pina --gpus 0 1
"""
import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PY = sys.executable
BASE = dict(modelo="efficientnet_v2_s", opt="sgd", lr=0.01, wd=5e-4, epocas=40, batch=32, im_res=224,
            aug="fuerte", ls=0.0, balance="peso")
ETAPAS = [
  ("A", [("A1", {}), ("A2", dict(opt="adamw", lr=3e-4, wd=0.05)), ("A3", dict(opt="adamw", lr=1e-4, wd=0.05)),
         ("A4", dict(lr=0.003))]),
  ("B", [("B1", dict(balance="muestreo")), ("B2", dict(ls=0.1)), ("B3", dict(aug="base")), ("B4", dict(epocas=80))]),
  ("C", [("C1", dict(im_res=384, batch=16))]),
  ("D", [("D1", dict(modelo="convnext_tiny")), ("D2", dict(modelo="swin_t")), ("D3", dict(modelo="mobilenet_v3_large")),
         ("D4", dict(modelo="timm:convnext_tiny.fb_in22k_ft_in1k")),            # misma red, preentrenada en ImageNet-22k
         ("D5", dict(modelo="timm:eva02_small_patch14_224.mim_in22k", im_res=224))]),   # ViT pequeño, solo 224
]
candado = threading.Lock()


def hechos(fruta):
  ruta = AQUI / "resultados_cv.csv"
  if not ruta.exists():
    return {}
  return {r["nombre"]: float(r["f1_oof"]) for r in csv.DictReader(open(ruta, encoding="utf-8")) if r["fruta"] == fruta}


def correr(fruta, nombre, cfg, gpu):
  if nombre in hechos(fruta):
    return
  arg = [PY, "-u", str(AQUI / "cv.py"), "--fruta", fruta, "--nombre", nombre, "--gpu", str(gpu)]
  for k, v in cfg.items():
    arg += [f"--{k}", str(v)]
  with candado:
    print(f"[GPU {gpu}] {fruta} {nombre}: {json.dumps(cfg)}", flush=True)
  with open(AQUI / "logs" / f"{fruta}__{nombre}.log", "w", encoding="utf-8") as log:
    r = subprocess.run(arg, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
  with candado:
    f1 = hechos(fruta).get(nombre)
    print(f"[GPU {gpu}] {fruta} {nombre}: " + (f"F1 OOF {f1:.4f}" if f1 is not None else f"FALLÓ (código {r.returncode})"), flush=True)


def fruta_completa(fruta, gpu):
  mejor, f1_mejor, quien = dict(BASE), -1.0, None
  for etapa, cfgs in ETAPAS:
    if etapa == "C" and fruta == "mora":
      continue
    inicio = dict(mejor)                       # todas las variantes de la etapa parten de la mejor hasta ahora
    for nombre, cambio in cfgs:
      cfg = {**inicio, **cambio}
      correr(fruta, nombre, cfg, gpu)
      f1 = hechos(fruta).get(nombre, -1.0)
      if f1 > f1_mejor:
        mejor, f1_mejor, quien = cfg, f1, nombre
    with candado:
      print(f"[GPU {gpu}] {fruta}: tras la etapa {etapa} la mejor es {quien} (F1 OOF {f1_mejor:.4f}) -> {json.dumps(mejor)}", flush=True)


def main(a):
  (AQUI / "logs").mkdir(exist_ok=True)
  cola = queue.Queue()
  for f in a.frutas:
    cola.put(f)
  def trabajador(gpu):
    while True:
      try:
        f = cola.get_nowait()
      except queue.Empty:
        return
      fruta_completa(f, gpu)
  hilos = [threading.Thread(target=trabajador, args=(g,)) for g in a.gpus]
  for h in hilos:
    h.start()
  for h in hilos:
    h.join()
  print("BÚSQUEDA TERMINADA", flush=True)


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--frutas", nargs="+", default=["mora", "banano", "pina"])
  p.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
  main(p.parse_args())
