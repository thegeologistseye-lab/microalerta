"""Exportación de reportes a Excel para el equipo y la comunidad científica."""
import io
import json

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from . import science

COLUMNAS = ["ID", "Fecha", "Punto", "Placa", "Tipo", "Captación", "Grado", "Partículas", "Control",
            "Volumen (mL)", "Área (cm²)", "Horas", "part./mL", "TDC PCM/(m²·día)", "Lectura",
            "Estado", "Comentario", "Autor", "Temp. (°C)", "Humedad (%)", "Viento (km/h)",
            "Dirección (°)", "Fuente clima", "Observaciones"]


CAP = {"agua": "Con agua", "seca": "Seca"}


def libro(reportes) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Reportes"
    ws.append(COLUMNAS)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="13203A")
    for r in reportes:
        cl = json.loads(r["clima"]) if r["clima"] else {}
        ws.append([r["id"], r["creado"], r["punto"], r["placa"], r["tipo"], CAP[r["captacion"]], r["grado"],
                   r["particulas"], r["control"], r["volumen_ml"], r["area_cm2"], r["horas"],
                   round(r["conc"], 3), round(r["tdc"]), science.lectura(r["conc"]) if r["captacion"] == "agua" else "", r["estado"], r["comentario"],
                   r["autor"], cl.get("temperatura"), cl.get("humedad"), cl.get("viento"),
                   cl.get("direccion"), cl.get("fuente"), r["obs"]])
    for i, _ in enumerate(COLUMNAS, 1):
        ws.column_dimensions[get_column_letter(i)].width = 14
    ws.freeze_panes = "A2"

    res = wb.create_sheet("Resumen por punto")
    res.append(["Punto", "Reportes aprobados", "Promedio part./mL", "Máximo part./mL", "Última lectura"])
    for c in res[1]:
        c.font = Font(bold=True)
    por = {}
    for r in reportes:
        if r["estado"] == "aprobado" and r["captacion"] == "agua" and "blanco" not in r["tipo"].lower():
            por.setdefault(r["punto"], []).append(r)
    for punto, rs in sorted(por.items()):
        vals = [x["conc"] for x in rs]
        res.append([punto, len(rs), round(sum(vals) / len(vals), 3), round(max(vals), 3), science.lectura(rs[-1]["conc"])])
    res.column_dimensions["A"].width = 22
    nota = wb.create_sheet("Notas")
    for linea in [
        "MicroAlerta · Colegio Cervantino, Copiapó",
        "part./mL: partículas compatibles con microplásticos por mL de agua de la placa.",
        "TDC = máx(0, muestra − control) / (área × días), en PCM/(m²·día).",
        "Si se contó solo una parte del disco, el conteo se extiende al disco completo (contadas ÷ fracción).",
        "Confianza reforzada: ≥ 3 réplicas, ≥ 3 controles y media de las réplicas > media de los controles + 3·DE, "
        "con DE = máx(desviación de los controles con n − 1, √máx(media contada en los controles, 1) ÷ fracción). "
        "Si no, exploratorio.",
        "Captación seca (piloto de deposición seca): placa sin agua, enjuagada con 4 × 10 mL de agua destilada. "
        "Va sin lectura y fuera del resumen por punto: su part./mL no se compara con las placas con agua.",
        "Clasificación óptica presuntiva: solo Raman o FTIR confirman el polímero.",
        "Lectura (pocas, algunas, varias, muchas): rangos de referencia exploratorios 0,5 · 2 · 5 part./mL para comparar "
        "sectores y campañas; no es una escala sanitaria ni mide concentración en el aire.",
    ]:
        nota.append([linea])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
