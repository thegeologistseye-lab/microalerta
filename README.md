# MicroAlerta · servidor

App web instalable (PWA) y API para MicroAlerta: monitoreo ciudadano de partículas
compatibles con microplásticos depositadas desde el aire en Atacama.
Colegio Cervantino, Copiapó.

## Qué incluye

- **MicroAlerta Scan** (`scan/`): el programa en Python que recibe las fotos del disco teñido con Rojo de
  Nilo, arma la cuadrícula, cuenta las partículas que brillan y calcula la TDC con el mismo criterio de
  calidad que la app. Tiene su propio `README.md`, `requirements.txt` y pruebas (`cd scan && python -m pytest -q`).
- **La app** (`static/index.html`): la misma que se ve en Claude. Al abrirse desde este
  servidor detecta la API y activa cuentas, reportes reales, validación y galería.
  El clima y la calidad del aire (MP2,5 y MP10) llegan en vivo desde Open-Meteo.
- **Cuentas con roles**: `admin` valida reportes y sube fotos a la galería;
  `colegio` y `ciudadano` envían reportes.
- **Reportes con trazabilidad**: cada uno guarda punto, placa, tipo, conteo, control,
  volumen, área, horas, part./mL, TDC, nivel, foto, observaciones, el clima de
  Open-Meteo en ese momento y quién lo aprobó o rechazó.
- **Método con Rojo de Nilo**: el formulario acepta la parte del disco que se contó (con el celular, cerca
  del 40 %) y extiende el conteo al disco completo, como MicroAlerta Scan; también se puede cargar el
  `resultado.json` del programa y el formulario se llena solo.
- **Criterio de calidad** (`/api/quality` y la tarjeta «¿Confianza reforzada?»): la misma fórmula del
  protocolo y de MicroAlerta Scan. N = contadas ÷ parte del disco analizada; DE = máx(desviación de los
  controles con n − 1, √máx(media contada en los controles, 1) ÷ parte media analizada); «confianza
  reforzada» si hay ≥ 3 réplicas, ≥ 3 controles y media de N de las réplicas > media de N de los
  controles + 3·DE; si no, «exploratorio». Está en `microalerta/science.py`, en el JavaScript de la app y
  en el programa: si cambia en uno, hay que cambiarla en los tres.
- **Validación**: nada aparece en el mapa hasta que un admin lo aprueba; rechazar
  exige un motivo.
- **Galería del microscopio** por categoría (fibras, fragmentos, films, orgánicas, Raman).
- **Excel** (`/api/export.xlsx`, solo admin): reportes, resumen por punto y notas.
- **Colegios de la red** (`/api/schools`): cualquier cuenta registra un colegio; aparece en el mapa cuando un admin lo aprueba.
- **Datos reales de campañas** (`/api/campaigns`, escribir solo admin): reemplazan los datos de simulación de los sectores del colegio.
- **Seguridad**: contraseñas con hash, límite de intentos de inicio de sesión, fotos
  re-codificadas (se borran metadatos como la ubicación GPS), fotos de reportes visibles
  solo para su autor y los admin.

## Ejecutar en tu computador

```bash
pip install -r requirements.txt
python app.py
```

Abre http://localhost:8000. La primera vez se crea la cuenta `admin` y su contraseña
aparece **una sola vez** en la terminal. Para elegirla tú:

```bash
MICROALERTA_ADMIN_PASSWORD="una-clave-larga" python app.py      # Mac/Linux
set MICROALERTA_ADMIN_PASSWORD=una-clave-larga && python app.py  # Windows
```

Agregar cuentas para colegios o vecinos:

```bash
python app.py --crear-usuario
```

## Pruebas

```bash
python -m pytest -q tests                                   # app
cd scan && pip install -r requirements.txt && python -m pytest -q   # MicroAlerta Scan
```

## Variables de entorno

| Variable | Para qué |
|---|---|
| `MICROALERTA_SECRET` | Firma las sesiones. Obligatoria en Render. |
| `MICROALERTA_ADMIN_PASSWORD` | Contraseña de la cuenta admin inicial. |
| `MICROALERTA_DATA_DIR` | Carpeta de la base de datos y las fotos (en Render, la ruta del disco). |
| `MICROALERTA_HTTPS` | `1` en producción (cookies seguras). `app.py` lo pone en `0` en local. |

## Estructura

```
app.py              servidor local y alta de cuentas
wsgi.py             entrada para Render (waitress)
microalerta/
  __init__.py       crea la app y la cuenta admin
  config.py         protocolo, umbrales y niveles MP2,5/MP10
  science.py        part./mL, TDC, lectura por rangos de referencia, avisos de control
  db.py             esquema SQLite
  api.py            sesión, reportes, validación, galería, Excel
  weather.py        clima de Open-Meteo para cada reporte
  excel.py          exportación
static/             la app (index.html), manifest, service worker e íconos
herramientas/       programas que generan las imágenes: paisajes, relieve del mapa y aparato en 3D
tests/              pruebas de la app
scan/               MicroAlerta Scan: programa en Python que cuenta las partículas (ver scan/README.md)
LICENSE             licencia MIT
```

Ver `DESPLIEGUE_RENDER.md` para publicarla en internet.

## Licencia

Código bajo licencia MIT (ver `LICENSE`), incluido MicroAlerta Scan.
El relieve del mapa sale de datos SRTM de la NASA y el USGS; la Ruta 5 y las manchas urbanas, de Natural Earth. Ambos son de dominio público.
