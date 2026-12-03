# Fase 4 – Monitoreo: propina generosa en taxis de Nueva York

**Proyecto Integrado – Modelos y Simulación de Sistemas I – Universidad de Antioquia (2026-2)** · Docente: Andrés Felipe Parra Barragán

**Versión entregada (Entrega 3):** etiqueta de Git [`entrega-3`](https://github.com/moskitoro/nyc-taxi-propinas/tree/entrega-3) en la rama `main`.

| Integrante | Correo |
| --- | --- |
| Oscar Julian Toro Arroyave | <o.toro@udea.edu.co> |
| Esteban Barrera Sanabria | <esteban.barreras@udea.edu.co> |

Objetivo: comprobar cómo se usa la API de la Fase 3 e identificar qué versión del modelo predice. La API de `fase-3/` **no se modifica**: esta fase la envuelve con un registro de cada llamada a `/predict` y agrega un script que calcula dos métricas de operación.

## 1. Estructura

```text
fase-4/
├── api_registro.py        # la API de la Fase 3 + middleware que registra cada llamada a /predict
├── registro.py            # escritura del CSV (modo agregar, encabezado solo al crearlo)
├── monitoreo.py           # total de solicitudes y porcentaje de fallidas
├── Dockerfile             # se construye desde la raíz del repositorio
├── docs/evidencia/        # capturas D1–D4 (sección 6)
├── logs/
│   └── registro_muestra.csv   # registro de la ejecución del reporte (sección 5)
└── tests/test_monitoreo.py    # 5 pruebas del registro y del script
```

## 2. Registro de las solicitudes

Cada llamada a `POST /predict` agrega **una fila** al archivo `logs/registro_predicciones.csv`, incluidas las rechazadas por validación:

| Columna | Contenido |
| --- | --- |
| `fecha_hora` | Fecha y hora de la solicitud en UTC (reloj del contenedor), formato ISO 8601. |
| `estado_http` | Código devuelto: `200`, `422` (entrada inválida), `503` (modelo no disponible), `500`. |
| `version` | Versión del modelo que produjo la respuesta. Vacía si la solicitud se rechazó antes de usar el modelo. |
| `prediccion` | `1` o `0`. Vacía en un error. |

Cómo se registra: la ruta `/predict` de la Fase 3 deja la versión y la predicción en `request.state`; el middleware de `api_registro.py` espera el resultado de la solicitud y escribe la fila con el código final. Así, una entrada que FastAPI rechaza antes de llegar a la función de predicción (422) también queda registrada, y cada intento genera **una sola fila**. El archivo se abre en modo de agregar, se protege con un candado para solicitudes simultáneas y se conserva entre ejecuciones. `/health` y `/train` no se registran.

Ubicación: `fase-4/logs/registro_predicciones.csv` en local, `/app/logs/registro_predicciones.csv` en Docker (carpeta montada desde `fase-4/logs`). Se cambia con la variable `REGISTRO_PATH`.

## 3. Ejecución

### Iniciar la API con el registro habilitado

**Docker** (desde la raíz del repositorio):

```bash
docker build -f fase-4/Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t nyc-taxi-propinas:fase4 .
docker run --rm -p 8000:8000 \
  -v "${PWD}/fase-2/data:/app/data:ro" \
  -v "${PWD}/fase-2/models:/app/models" \
  -v "${PWD}/fase-4/logs:/app/logs" \
  -e MODELO_VERSION=v2 \
  nyc-taxi-propinas:fase4
```

En PowerShell (Windows), en una sola línea:

```powershell
docker run -d --name api4 -p 8000:8000 -v "${PWD}\fase-2\data:/app/data:ro" -v "${PWD}\fase-2\models:/app/models" -v "${PWD}\fase-4\logs:/app/logs" -e MODELO_VERSION=v2 nyc-taxi-propinas:fase4
```

**Local** (Python 3.13, con `pip install -r ../fase-3/requirements.txt`):

```bash
cd fase-4
MODELO_VERSION=v2 uvicorn api_registro:app --host 0.0.0.0 --port 8000
```

### Enviar las solicitudes del ensayo

Desde `fase-3`, con el cliente de la Fase 3:

```bash
python cliente.py                                         # válida: viaje corto en Manhattan
python cliente.py --input data/ejemplo_viaje_aeropuerto.json   # válida: viaje a JFK
python cliente.py --sin fare_amount                       # inválida: falta la tarifa
```

### Calcular las métricas

```bash
cd fase-4
python monitoreo.py                                    # registro de la ejecución actual
python monitoreo.py --registro logs/registro_muestra.csv
# en Docker, con el contenedor corriendo:
docker exec <contenedor> python monitoreo.py
```

El script cuenta las filas de datos, cuenta las que tienen un código entre 400 y 599, divide y multiplica por 100. Si el registro está vacío o no existe, muestra `Total de solicitudes: 0` y `sin solicitudes` para el porcentaje.

### Pruebas

```bash
cd fase-4
python -m pytest -v
```

| Prueba | Qué comprueba |
| --- | --- |
| `test_ensayo_de_la_especificacion_dos_validas_y_una_invalida` | 2 válidas + 1 sin variable → 3 filas (`200, 200, 422`), la rechazada sin versión ni predicción, y el script da 3 solicitudes y 33,3 %. |
| `test_health_y_train_no_se_registran` | Solo `/predict` escribe en el registro. |
| `test_modelo_no_disponible_se_registra_como_503` | Un 503 también queda registrado. |
| `test_el_historial_se_conserva_entre_ejecuciones` | Dos arranques de la API agregan filas al mismo archivo con un solo encabezado. |
| `test_registro_vacio_o_inexistente` | Registro vacío → total 0 y «sin solicitudes». |

## 4. Versiones del modelo

Se reutilizan las dos versiones de la Fase 2, guardadas en `fase-2/models/`, y la creada al probar `/train` en la Fase 3:

| Versión | Configuración | ROC-AUC prueba | Exactitud balanceada | Estado |
| --- | --- | --- | --- | --- |
| `v1` | 5 % de los viajes con tarjeta, semilla 42 (reproduce la Fase 1) | 0,6661 | 0,6106 | anterior |
| **`v2`** | 10 % de los viajes con tarjeta, semilla 42 | **0,6685** | **0,6133** | **activa** |
| `v3` | Creada con `POST /train` (5 %, semilla 42); reproduce a `v1` | 0,6661 | 0,6106 | candidata guardada |

- **Cuál usa la API:** la indicada en `MODELO_VERSION` (por defecto `v2`). Se ve en `GET /health` (`version_configurada`), en cada respuesta de `/predict` (`version`) y en la columna `version` del registro.
- **Cómo volver a la anterior:** reiniciar la API con `MODELO_VERSION=v1` (en Docker: `-e MODELO_VERSION=v1`). No hay que copiar ni borrar archivos: ambas versiones siguen en `fase-2/models/`.
- `v3` (creada con `POST /train`) queda en la misma carpeta y se activaría igual, con `MODELO_VERSION=v3`. No se activa porque no mejora a `v2` (ROC-AUC 0,6661 frente a 0,6685), como pide la política de la sección 5.

## 5. Reporte

Ejecución en Docker Desktop sobre Windows 11 (x64), con la imagen `nyc-taxi-propinas:fase4` y el registro montado en `fase-4/logs` (capturas D1–D3).

**Solicitudes enviadas** (sobre un registro vacío, con la versión `v2` activa):

| # | Solicitud | Respuesta |
| --- | --- | --- |
| 1 | `data/ejemplo_viaje.json`: viaje de 1,8 millas en Manhattan, tarifa 10 USD | `200` · `prediccion = 0` (probabilidad 0,4545) · `v2` |
| 2 | `data/ejemplo_viaje_aeropuerto.json`: viaje de 17,3 millas de Midtown a JFK, tarifa 52 USD | `200` · `prediccion = 0` (probabilidad 0,4895) · `v2` |
| 3 | El mismo viaje 1 **sin `fare_amount`** | `422` · `Falta la variable obligatoria 'fare_amount'.` |

**Registro guardado** (`logs/registro_muestra.csv`):

```csv
fecha_hora,estado_http,version,prediccion
2026-12-03T23:39:47,200,v2,0
2026-12-03T23:39:47,200,v2,0
2026-12-03T23:39:47,422,,
```

**Salida de `docker exec api4 python monitoreo.py`:**

```text
Total de solicitudes: 3
Porcentaje de solicitudes fallidas: 33,3 % (1 de 3)
Por código HTTP: 200: 2, 422: 1
Versión que predijo: v2: 2
```

| Indicador | Valor |
| --- | --- |
| Total de solicitudes | **3** |
| Porcentaje de solicitudes fallidas (HTTP 4xx o 5xx) | **33,3 %** (1 de 3) |

**Interpretación:** la API procesó dos viajes con la versión `v2` y rechazó el tercero porque le faltaba la tarifa (`fare_amount`); la tasa de fallos fue 1/3 (33,3 %). Ese rechazo era el resultado esperado de la prueba de validación, no una falla del servicio: el error se corrige en quien envía los datos. Este porcentaje describe el funcionamiento de la API, no la calidad del modelo, porque para medir si acertó haría falta la propina real de cada viaje.

### Política de reentrenamiento

Cada vez que la TLC publique un mes nuevo de viajes de taxis amarillos (con la propina real de los pagos con tarjeta), un integrante del equipo ejecutará `POST /train` con ese archivo para crear una versión candidata. El equipo comparará la candidata y la versión activa con el **ROC-AUC** (la métrica principal de la Fase 2) sobre los mismos viajes reservados de ese mes, que ninguna de las dos usó para entrenar. La candidata se activa con `MODELO_VERSION` solo si su ROC-AUC supera al de la activa en al menos 0,005 sin bajar la exactitud balanceada; si no, se conserva la activa y la candidata queda guardada.

## 6. Evidencia de ejecución

Docker Desktop sobre Windows 11 (x64), motor Docker 29.4.1 `linux/amd64`, imagen `python:3.13-slim`.

| Paso | Comando (resumido) | Resultado | Captura |
| --- | --- | --- | --- |
| API con registro y versión identificada | `docker run -d --name api4 ... -v "${PWD}\fase-4\logs:/app/logs" -e MODELO_VERSION=v2 nyc-taxi-propinas:fase4` y `curl.exe http://localhost:8000/health` | Uvicorn en `0.0.0.0:8000`; `version_configurada: v2`; disponibles `v1`, `v2`, `v3`. | [D1](docs/evidencia/D1.png) |
| Dos solicitudes válidas y una inválida | Los tres comandos de `cliente.py` (sección 3) | `200` (v2), `200` (v2) y `422` por falta de `fare_amount`. | [D2](docs/evidencia/D2.png) |
| Registro y métricas | `Get-Content fase-4\logs\registro_predicciones.csv` y `docker exec api4 python monitoreo.py` | 3 filas (`200, 200, 422`); **3 solicitudes, 33,3 % fallidas**. | [D3](docs/evidencia/D3.png) |
| Pruebas | `docker run --rm nyc-taxi-propinas:fase4 python -m pytest -v` | **5 passed**. | [D4](docs/evidencia/D4.png) |

Las capturas están en [`docs/evidencia/`](docs/evidencia/).

## 7. Trabajo colaborativo (Git Flow)

Igual que en las fases anteriores: rama `feature/fase-3-y-4` creada desde `develop`, Pull Request revisado por el otro integrante hacia `develop`, y de `develop` a `main` con la etiqueta `entrega-3`.

## 8. Fuentes consultadas y código externo

- Documentación de Starlette y FastAPI sobre *middleware* HTTP y `request.state`.
- Documentación de Python: módulo `csv` (`DictWriter`, `DictReader`), `threading.Lock` y `argparse`.
- Especificación técnica de las fases 3 y 4 del curso (ejemplo del registro y del cálculo de la tasa de fallos).
- Herramientas de IA: se usó Claude (Anthropic) como asistente para organizar el código, las pruebas y la documentación; el equipo revisó, ejecutó y verificó los resultados.
