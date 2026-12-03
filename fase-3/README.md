# Fase 3 – API REST: propina generosa en taxis de Nueva York

**Proyecto Integrado – Modelos y Simulación de Sistemas I – Universidad de Antioquia (2026-2)** · Docente: Andrés Felipe Parra Barragán

| Integrante | Correo |
| --- | --- |
| Oscar Julian Toro Arroyave | <o.toro@udea.edu.co> |
| Esteban Barrera Sanabria | <esteban.barreras@udea.edu.co> |

La API permite consultar el modelo y entrenar versiones nuevas mediante solicitudes HTTP. **No cambia el problema, los datos ni el modelo de la Fase 2**: reutiliza el paquete `fase-2/propinas/` (esquema de entrada, variables derivadas, Pipeline guardado con su imputación y one-hot, versionamiento) y las versiones `v1` y `v2` de `fase-2/models/`.

- **Problema:** clasificación binaria. `prediccion = 1` si se espera una propina **≥ 20 % de la tarifa**, `0` si menor.
- **Framework:** FastAPI + Uvicorn.

## 1. Estructura

```text
fase-3/
├── api.py                 # la API: /health, /predict, /train (crear_app y configuración)
├── cliente.py             # cliente de prueba (Python estándar): /health + una predicción
├── requirements.txt       # versiones fijas (las del modelo de la Fase 2 + FastAPI)
├── Dockerfile             # se construye desde la raíz del repositorio
├── data/
│   ├── ejemplo_viaje.json             # viaje corto en Manhattan (fila 1 de fase-2/data/ejemplo_prediccion.csv)
│   └── ejemplo_viaje_aeropuerto.json  # viaje Midtown → JFK (fila 2 del mismo CSV)
└── tests/
    ├── conftest.py        # modelo pequeño entrenado con datos sintéticos (no usa los modelos reales)
    └── test_api.py        # 8 pruebas (las 3 obligatorias + 5 adicionales)
```

## 2. Operaciones

| Operación | Qué hace | Respuesta |
| --- | --- | --- |
| `GET /health` | Indica que la API está en ejecución, la versión configurada y las disponibles. | `200` |
| `POST /predict` | Recibe **un viaje** en JSON, carga la versión configurada, aplica las mismas transformaciones guardadas y predice. | `200` con `prediccion`, `significado`, `probabilidad_propina_generosa` y `version` |
| `POST /train` | Entrena con los datos y la configuración de la Fase 2 (archivo `yellow_tripdata_2015-01.csv`, objetivo `propina_generosa`, semilla 42, muestra del 5 %). Guarda una versión nueva con `modelo.joblib`, `metrics.json` y `metadata.json`. **Nunca sobrescribe** una versión existente. Acepta cuerpo vacío o `{"version": "v3"}`. | `201` con el identificador de la versión nueva |

La documentación interactiva queda en <http://localhost:8000/docs> mientras la API está corriendo.

### Ejemplo de solicitud y respuesta (`/predict`)

Viaje de `data/ejemplo_viaje.json` (las claves y los tipos son los mismos del CSV con que se entrenó: números como números, fechas como texto):

```json
{"VendorID": 2, "tpep_pickup_datetime": "2015-01-15 08:12:00", "tpep_dropoff_datetime": "2015-01-15 08:24:30",
 "passenger_count": 1, "trip_distance": 1.8, "pickup_longitude": -73.9857, "pickup_latitude": 40.7484,
 "RateCodeID": 1, "dropoff_longitude": -73.9712, "dropoff_latitude": 40.7644,
 "fare_amount": 10.0, "extra": 0.0, "tolls_amount": 0.0}
```

Respuesta (versión `v2`):

```json
{"prediccion": 0, "significado": "no generosa: propina menor al 20 % de la tarifa",
 "probabilidad_propina_generosa": 0.4545, "version": "v2"}
```

La probabilidad coincide con la que da `predict.py` de la Fase 2 para la fila 1 de `ejemplo_prediccion.csv` con `v2`: la API usa exactamente el mismo preprocesamiento y modelo.

## 3. Entrada y errores

| Variable (clave JSON) | Tipo |
| --- | --- |
| `VendorID` | entero (categórica: 1 o 2) |
| `tpep_pickup_datetime`, `tpep_dropoff_datetime` | texto con fecha y hora `AAAA-MM-DD HH:MM:SS` |
| `passenger_count` | entero |
| `trip_distance` | número (millas) |
| `pickup_longitude`, `pickup_latitude`, `dropoff_longitude`, `dropoff_latitude` | número (grados) |
| `RateCodeID` | entero (categórica: 1 a 6) |
| `fare_amount`, `extra`, `tolls_amount` | número (USD) |

| Situación | Respuesta |
| --- | --- |
| Falta una variable | `422` · `{"error": "Falta la variable obligatoria 'fare_amount'."}` |
| Tipo incompatible (texto en un número, `"10"` entre comillas, fecha no válida) | `422` · `{"error": "La variable 'fare_amount' debe ser número decimal (USD) o null; se recibió 'diez'."}` |
| El cuerpo no es un objeto JSON | `422` con la lista de variables esperadas |
| Valor `null` (dato faltante) | **No es error.** Se aplica la regla guardada en la Fase 2: numéricas → mediana del entrenamiento; `VendorID`/`RateCodeID` → se ignoran (one-hot en 0); fecha nula → variables de tiempo imputadas. |
| Coordenadas en 0 o fuera de Nueva York | Se tratan como faltantes, igual que en la Fase 2 (`coords_faltantes = 1`). |
| Claves adicionales (por ejemplo `tip_amount` o `propina_generosa`) | Se ignoran: la predicción **no necesita la variable objetivo**. |
| La versión configurada no existe o su archivo fue alterado (sha256) | `503` · el mensaje indica las versiones disponibles y cómo cambiarla. |
| `/train` sin el archivo de datos | `503` con la ruta esperada. |
| `/train` con una versión que ya existe | `409`; la versión anterior queda intacta. |

## 4. Configuración y selección de versión

La API se configura con variables de entorno:

| Variable | Para qué | Por defecto (local) | Por defecto (Docker) |
| --- | --- | --- | --- |
| `MODELO_VERSION` | **Versión que usa `/predict`** | `v2` | `v2` |
| `MODELOS_DIR` | Carpeta con las versiones | `fase-2/models` | `/app/models` (montada) |
| `DATOS_ENTRENAMIENTO` | CSV que usa `/train` | `fase-2/data/yellow_tripdata_2015-01.csv` | `/app/data/yellow_tripdata_2015-01.csv` (montada) |
| `FRACCION_MUESTRA` | Fracción de viajes con tarjeta para `/train` | `0.05` | `0.05` |
| `SEMILLA` | Semilla de `/train` | `42` | `42` |

**Cómo seleccionar una versión disponible:** `GET /health` lista las versiones en `versiones_disponibles`. Para usar otra, se inicia la API con `MODELO_VERSION`, por ejemplo `MODELO_VERSION=v1 uvicorn api:app --port 8000` (local) o `docker run -e MODELO_VERSION=v1 ...` (Docker). La versión activa es `v2` (ROC-AUC de prueba 0,6685 frente a 0,6661 de `v1`). Una versión creada con `/train` no se activa sola: hay que reiniciar la API con su identificador.

## 5. Ejecución

### Local (Python 3.13)

```bash
cd fase-3
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

En otra terminal:

```bash
cd fase-3
python cliente.py                                         # /health + predicción con data/ejemplo_viaje.json
python cliente.py --input data/ejemplo_viaje_aeropuerto.json
python cliente.py --sin fare_amount                       # muestra el rechazo por variable faltante
```

Con `curl`:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @data/ejemplo_viaje.json
curl -X POST http://localhost:8000/train
```

### Docker

Desde la **raíz del repositorio** (la imagen copia el paquete `propinas` y los modelos de la Fase 2):

```bash
docker build -f fase-3/Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t nyc-taxi-propinas:fase3 .
docker run --rm -p 8000:8000 \
  -v "${PWD}/fase-2/data:/app/data:ro" \
  -v "${PWD}/fase-2/models:/app/models" \
  nyc-taxi-propinas:fase3
```

- **Puerto:** `8000` (el servidor escucha en `0.0.0.0` dentro del contenedor; `-p 8000:8000` lo publica).
- **Datos:** `fase-2/data` montado en `/app/data` (solo lectura); ahí debe estar `yellow_tripdata_2015-01.csv` para usar `/train` (ver `fase-2/README.md`, sección 5).
- **Modelos:** `fase-2/models` montado en `/app/models`. Las versiones que cree `/train` quedan en el computador después de cerrar el contenedor.
- En Linux, si aparece un error de permisos al guardar una versión, agregar `--user "$(id -u):$(id -g)"` (igual que en la Fase 2).
- Otra versión: agregar `-e MODELO_VERSION=v1`.

## 6. Pruebas

```bash
cd fase-3
python -m pytest -v
# o dentro del contenedor:
docker run --rm nyc-taxi-propinas:fase3 python -m pytest -v
```

Las pruebas entrenan en unos segundos un modelo pequeño con datos sintéticos (el mismo generador de las pruebas de la Fase 2) en una carpeta temporal; no tocan `fase-2/models/`.

| Prueba | Qué comprueba |
| --- | --- |
| `test_1_health_responde_200` | `/health` responde 200 e informa el estado. |
| `test_2_entrada_valida_devuelve_prediccion_y_version` | Un viaje válido devuelve 200, `prediccion` (0 o 1) y `version`. |
| `test_3_campo_obligatorio_ausente_se_rechaza` | Sin `fare_amount` responde 422 y el mensaje nombra la variable. |
| `test_tipo_incompatible_se_rechaza` | Texto en un número y fecha no válida → 422 con la variable. |
| `test_nulos_permitidos_se_imputan_como_en_la_fase_2` | `null` en varias variables → 200. |
| `test_no_necesita_ni_usa_la_variable_objetivo` | Enviar la propina o el objetivo no cambia la respuesta. |
| `test_modelo_no_disponible_devuelve_503` | Versión inexistente → 503 con las disponibles. |
| `test_train_guarda_una_version_nueva_y_conserva_las_anteriores` | `/train` crea la carpeta con los 3 archivos, `v1` queda igual y repetir el identificador da 409. |

Resultado: **8 passed** (las pruebas de la Fase 2 siguen pasando: 43 passed, 1 skipped).

## 7. Comprobación de `/train` (manual)

Con la API corriendo en Docker y el CSV en `fase-2/data/`:

```bash
curl -X POST http://localhost:8000/train
```

Respuesta esperada: `201` con `"version": "v3"`, la carpeta `models/v3` y sus archivos (`metadata.json`, `metrics.json`, `modelo.joblib`), el ROC-AUC de prueba y la versión activa. La carpeta `fase-2/models/v3/` aparece en el computador y `v1` y `v2` no cambian. La API sigue prediciendo con `v2` hasta que se reinicie con `MODELO_VERSION=v3`.

## 8. Evidencia

| Paso | Comando | Captura |
| --- | --- | --- |
| Construir e iniciar el contenedor | `docker build ...` y `docker run ...` (sección 5) | [C1](docs/evidencia/C1.png) |
| `/health` y predicción con el cliente | `python cliente.py` | [C2](docs/evidencia/C2.png) |
| `/train` y versión nueva guardada | `curl -X POST http://localhost:8000/train` y `ls fase-2/models` | [C3](docs/evidencia/C3.png) |
| Pruebas | `docker run --rm nyc-taxi-propinas:fase3 python -m pytest -v` | [C4](docs/evidencia/C4.png) |
