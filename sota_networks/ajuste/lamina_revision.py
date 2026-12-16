"""Lámina para que un agrónomo revise las etiquetas de una clase: cada recorte numerado con lo que opina el
modelo nuevo (ensamble A2+F2, predicción fuera de pliegue: el modelo NO vio esa foto al entrenar) + Excel para anotar.
Uso: python lamina_revision.py mora_moho_gris   -> revision_etiquetas/<clase>.pdf y <clase>.xlsx"""
import sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
clase = sys.argv[1]; fruta = clase.split("_")[0]
AQUI = Path(__file__).parent; DATA = AQUI.parents[1] / "Algorithm" / "data_v2_512" / clase; SAL = AQUI / "revision_etiquetas"
d = [np.load(AQUI / "oof" / f"{fruta}__{k}.npz", allow_pickle=True) for k in ("A2", "F2")]
nombres, clases = d[1]["nombres"], [str(c) for c in d[1]["clases"]]
P = np.mean([z["P"].mean(0)[[{n: i for i, n in enumerate(z["nombres"])}[n] for n in nombres]] for z in d], 0)
bonito = lambda c: c.split("_", 1)[1].replace("_", " ")
idx = [i for i, n in enumerate(nombres) if (DATA / n).exists()]
idx.sort(key=lambda i: P[i, clases.index(clase)])          # primero las que el modelo menos cree de la clase
F = lambda s: ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", s)
COL, FIL, LADO, MARG = 4, 5, 560, 40                          # 20 por página carta a 150 ppp aprox.
W, H = COL * LADO + 2 * MARG, FIL * (LADO + 90) + 2 * MARG + 120
paginas, filas = [], []
for p0 in range(0, len(idx), COL * FIL):
    pg = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(pg)
    dr.text((MARG, MARG), f"Revisión de etiquetas: {bonito(clase)} ({len(idx)} recortes) — ¿cada uno es realmente {bonito(clase)}?", fill="black", font=F(40))
    dr.text((MARG, MARG + 55), "Debajo: lo que opina el modelo. Anote la respuesta en el Excel con el mismo número.", fill=(90, 90, 90), font=F(30))
    for k, i in enumerate(idx[p0:p0 + COL * FIL]):
        n = p0 + k + 1; x = MARG + (k % COL) * LADO; y = MARG + 120 + (k // COL) * (LADO + 90)
        im = Image.open(DATA / nombres[i]).convert("RGBA"); fondo = Image.new("RGBA", im.size, "white")
        im = Image.alpha_composite(fondo, im).convert("RGB"); e = (LADO - 20) / max(im.size)
        im = im.resize((round(im.width * e), round(im.height * e)), Image.LANCZOS)   # amplía también los pequeños
        pg.paste(im, (x + (LADO - im.width) // 2, y + (LADO - 20 - im.height) // 2))
        dr.rectangle([x + 4, y - 4, x + LADO - 8, y + LADO + 80], outline=(200, 200, 200), width=2)
        dr.rounded_rectangle([x + 10, y + 4, x + 90, y + 64], 12, fill=(30, 70, 40)); dr.text((x + 50, y + 34), str(n), fill="white", font=F(40), anchor="mm")
        pr = clases[int(P[i].argmax())]; ok = pr == clase
        dr.text((x + 14, y + LADO - 14), f"Modelo: {bonito(pr)} {P[i].max():.0%}", fill=(30, 110, 50) if ok else (200, 40, 40), font=F(30))
        dr.text((x + 14, y + LADO + 26), nombres[i], fill=(110, 110, 110), font=F(22))
        filas.append((n, str(nombres[i]), bonito(clase), bonito(pr), round(float(P[i].max()), 2)))
    paginas.append(pg)
SAL.mkdir(exist_ok=True)
paginas[0].save(SAL / f"{clase}.pdf", save_all=True, append_images=paginas[1:], resolution=200)
wb = Workbook(); ws = wb.active; ws.title = "revision"
ws.append(["N.º", "Archivo", "Etiqueta actual", "Opinión del modelo", "Confianza del modelo",
           f"¿Es {bonito(clase)}? (sí / no)", "Si no, ¿qué es? (sana, antracnosis, moho gris, otra, no se ve)", "Observaciones"])
for f in filas: ws.append(list(f))
for c in ws[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1E4628"); c.alignment = Alignment(wrap_text=True, vertical="center")
for col, w in zip("ABCDEFGH", (6, 26, 14, 16, 12, 16, 30, 30)): ws.column_dimensions[col].width = w
for r in ws.iter_rows(min_row=2, min_col=5, max_col=5):
    r[0].number_format = "0%"
ws.freeze_panes = "A2"; wb.save(SAL / f"{clase}.xlsx")
print(len(idx), "recortes;", sum(f[3] != f[2] for f in filas), "en desacuerdo con el modelo ->", SAL)
