# Predicción de propina generosa en taxis de Nueva York

[![Pruebas](https://github.com/moskitoro/nyc-taxi-propinas/actions/workflows/pruebas.yml/badge.svg)](https://github.com/moskitoro/nyc-taxi-propinas/actions/workflows/pruebas.yml)

## Proyecto Integrado: Modelos y Simulación de Sistemas I – Universidad de Antioquia (2026)

**Docente:** Andrés Felipe Parra Barragán

| Integrante | Correo |
| --- | --- |
| Oscar Julian Toro Arroyave | <o.toro@udea.edu.co> |
| Esteban Barrera Sanabria | <esteban.barreras@udea.edu.co> |

---

## 1. Problema

Predecir si un pasajero de taxi amarillo en Nueva York dejará una propina generosa a partir de las características de su viaje (distancia, duración, hora, zona, número de pasajeros, tarifa, entre otras).

Es útil para que conductores y plataformas de transporte anticipen el comportamiento de propina de sus usuarios.

- **Tipo de problema:** clasificación binaria (aprendizaje supervisado).
- **Variable objetivo:** `propina_generosa`
  - `1` si la propina es **igual o mayor al 20 %** de la tarifa (`tip_amount / fare_amount >= 0.20`).
  - `0` si es menor al 20 %.
- **No es un problema de series temporales:** cada viaje se predice por sí mismo a partir de sus características.

## 2. Datos

- **Fuente:** [NYC Yellow Taxi Trip Data](https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data) (Kaggle), construido a partir de los *Trip Record Data* de la NYC Taxi and Limousine Commission (TLC).
- **Archivo usado:** `yellow_tripdata_2015-01.csv` (enero de 2015), con **12.748.986 viajes** y **19 columnas**.
- **Filtro:** solo viajes **pagados con tarjeta** y con tarifa mayor a cero (7.880.666 registros). En los registros de la TLC las propinas en efectivo no quedan registradas (aparecen como cero); incluir esos viajes haría que el modelo aprendiera el método de pago en lugar del comportamiento de propina.
- **Muestra de trabajo:** muestra aleatoria reproducible del 5 % de los viajes filtrados (semilla 42), leída por bloques para no cargar los 2 GB en memoria. Después de la limpieza quedan **391.615 viajes**: 313.292 para entrenamiento y 78.323 para prueba.
- **Balance de clases:** 69 % de los viajes tienen propina generosa y 31 % no.
- **Valores faltantes:** el archivo casi no tiene `NaN` explícitos (solo 3 en `improvement_surcharge`), pero los faltantes vienen **codificados como coordenadas en (0, 0) o fuera de Nueva York**: el GPS no registró la ubicación. Afectan al **1,9 %** de las coordenadas de recogida y al **1,75 %** de las de destino, dentro del rango de 0,1 % a 2 % que pide el proyecto. El notebook los convierte en `NaN` y los imputa dentro del pipeline (ver sección 4, *Calidad de datos*).

Los datos no se suben al repositorio por su tamaño: el notebook los descarga automáticamente desde Kaggle, y en la Fase 2 se ubican en `fase-2/data/` (ver `fase-2/README.md`, sección 5).

## 3. Estructura del repositorio

```bash
nyc-taxi-propinas/
├── README.md
├── requirements.txt
├── .github/workflows/pruebas.yml      # pruebas y construcción de Docker automáticas en GitHub
├── fase-1/
│   ├── fase1_modelo_predictivo.ipynb   # notebook ejecutable
│   └── modelo/
│       ├── modelo_propina_generosa.joblib   # pipeline entrenado (preprocesamiento + modelo)
│       └── metricas.json                    # métricas, variables y versiones
└── fase-2/                             # scripts y Docker (ver fase-2/README.md)
    ├── train.py                        # entrena y guarda una versión del modelo
    ├── predict.py                      # predice con una versión guardada
    ├── descargar_datos.py              # (opcional) descarga el CSV de Kaggle a data/
    ├── Dockerfile, .dockerignore
    ├── requirements.txt                # versiones fijas
    ├── propinas/                       # lógica compartida (datos, variables, modelo, versiones)
    ├── data/ejemplo_prediccion.csv     # 5 viajes para probar predict.py
    ├── models/                         # v1 y v2: modelo.joblib, metrics.json, metadata.json
    ├── outputs/                        # predicciones generadas
    └── tests/                          # pruebas con pytest
├── fase-3/                             # API REST (ver fase-3/README.md)
│   ├── api.py                          # /health, /predict, /train (reutiliza fase-2/propinas)
│   ├── cliente.py                      # cliente de prueba
│   ├── Dockerfile, requirements.txt
│   ├── data/                           # viajes de ejemplo en JSON
│   └── tests/                          # pruebas con pytest
└── fase-4/                             # monitoreo (ver fase-4/README.md)
    ├── api_registro.py                 # API de la Fase 3 + registro de cada /predict
    ├── registro.py, monitoreo.py       # registro CSV y métricas de operación
    ├── Dockerfile
    ├── logs/registro_muestra.csv       # registro usado en el reporte
    └── tests/
```

## 4. Fase 1 – Modelo predictivo

### Cómo ejecutar

**Opción A – Google Colab (recomendada):**

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/moskitoro/nyc-taxi-propinas/blob/main/fase-1/fase1_modelo_predictivo.ipynb)

Abrir el enlace y usar *Entorno de ejecución → Ejecutar todas*.

**Opción B – Local:**

```bash
git clone https://github.com/moskitoro/nyc-taxi-propinas.git
cd nyc-taxi-propinas
pip install -r requirements.txt
jupyter notebook fase-1/fase1_modelo_predictivo.ipynb
```

### Qué hace el notebook

1. **Carga** por bloques, filtro a pagos con tarjeta y muestreo reproducible.
2. **Exploración:** distribución de la variable objetivo y de la tasa de propina, tasa de propina generosa por hora, día, proveedor, código de tarifa, pasajeros, distancia y tarifa.
3. **Calidad de datos:**
   - Coordenadas en (0, 0) o fuera de Nueva York (≈ 2 % de los viajes): se convierten en **valores faltantes** y se imputan con la mediana dentro del pipeline; se agrega el indicador `coords_faltantes`.
   - Se eliminan registros imposibles: distancia ≤ 0 o ≥ 100 millas, duración < 1 min o > 3 h, pasajeros fuera de 1 a 6, propina negativa, tarifa ≥ 500 USD, códigos de tarifa inexistentes y velocidades ≥ 80 mph.
4. **Ingeniería de variables:** duración, velocidad, tarifa por milla, hora cíclica (seno/coseno), día de la semana, fin de semana, distancia a Midtown Manhattan, indicador de aeropuerto (JFK, LaGuardia, Newark).
5. **Modelos:** modelo base (clase mayoritaria), regresión logística y Gradient Boosting (`HistGradientBoostingClassifier`), con validación cruzada estratificada de 5 particiones y ajuste de hiperparámetros por búsqueda aleatoria.
6. **Evaluación final** en un conjunto de prueba reservado (20 %), usado una sola vez.
7. **Importancia de variables** por permutación.
8. **Guardado** del pipeline completo con `joblib`.

### Variables

**Predictoras:** `fare_amount`, `trip_distance`, `duracion_min`, `velocidad_mph`, `tarifa_por_milla`, `extra`, `tolls_amount`, `passenger_count`, `hora_sin`, `hora_cos`, `dia_semana`, `fin_de_semana`, coordenadas de recogida y destino, `dist_centro_recogida`, `dist_centro_destino`, `aeropuerto`, `coords_faltantes`, `vendorid`, `ratecodeid`.

**Excluidas:**

| Variable | Motivo |
| --- | --- |
| `tip_amount` | Es la propina; con ella se construye la variable objetivo (fuga directa). |
| `total_amount` | Incluye la propina (fuga directa). |
| `payment_type` | Después del filtro solo vale 1 (tarjeta); no aporta información. |
| `mta_tax`, `improvement_surcharge` | Prácticamente constantes. |
| `store_and_fwd_flag` | Prácticamente constante; describe la transmisión del registro, no el viaje. |
| Fechas originales | Se reemplazan por variables derivadas (hora, día, duración). |

> **Corrección respecto al informe inicial:** `fare_amount` **sí se usa** como predictora. La tarifa se conoce antes de que el pasajero decida la propina (aparece en la pantalla del taxi), así que no contiene la respuesta. El modelo recibe la tarifa, pero nunca la propina.

### Control de fuga de información

1. Se excluyen todas las variables que contienen la propina (`tip_amount`, `total_amount`) y se verifica con un `assert` en el código.
2. El conjunto de prueba se separa **antes** de cualquier ajuste y se usa una sola vez al final.
3. Imputación, escalado y codificación van **dentro de un `Pipeline`**, así que solo aprenden de los datos de entrenamiento en cada partición de la validación cruzada.
4. Se trabaja solo con pagos con tarjeta para que el modelo no aprenda el método de pago.

### Resultados (conjunto de prueba)

| Modelo | ROC-AUC | Exactitud balanceada | F1 macro | Exactitud |
| --- | --- | --- | --- | --- |
| Base (clase mayoritaria) | 0,500 | 0,500 | 0,408 | 0,690 |
| Regresión logística | 0,599 | 0,573 | 0,556 | 0,582 |
| Gradient Boosting | 0,666 | 0,610 | 0,587 | 0,608 |
| **Gradient Boosting ajustado** (elegido) | **0,666** | **0,611** | **0,588** | 0,609 |

Detalle por clase del modelo elegido:

| Clase | Precisión | Recall | F1 | Viajes en prueba |
| --- | --- | --- | --- | --- |
| No generosa (0) | 0,413 | 0,614 | 0,494 | 24.288 |
| Generosa (1) | 0,778 | 0,607 | 0,682 | 54.035 |

**Hiperparámetros elegidos:** `learning_rate = 0.1`, `max_iter = 300`, `max_leaf_nodes = 31`, `min_samples_leaf = 100`, `l2_regularization = 0.0`, `class_weight = "balanced"`.

**Sobreajuste:** el ROC-AUC en entrenamiento es 0,683 y en prueba 0,666 (diferencia de 0,017); en las demás métricas la diferencia es de alrededor de una centésima. El modelo generaliza a viajes que no vio.

### Interpretación

- **El modelo supera al modelo base** en las métricas que no se dejan engañar por la clase mayoritaria: ROC-AUC (0,666 frente a 0,500), exactitud balanceada (0,611 frente a 0,500) y F1 macro (0,588 frente a 0,408).
- **Por qué la exactitud es menor que la del modelo base:** el modelo base obtiene 69 % de exactitud solo por predecir siempre "generosa", sin detectar nunca un viaje con propina baja (recall de 0 en esa clase). Con el balanceo de clases, el modelo elegido detecta el **61 % de los viajes con propina no generosa** a cambio de equivocarse más en la clase mayoritaria. Para el uso del problema (anticipar qué viajes dejarán poca propina) esa detección es lo que importa.
- **Gradient Boosting frente a regresión logística:** el modelo de árboles gana cerca de 0,07 de ROC-AUC, lo que confirma que las relaciones entre las variables y la propina no son lineales, como se observó en el análisis exploratorio.
- **Techo del problema:** un ROC-AUC alrededor de 0,67 indica que las características del viaje explican una parte del comportamiento de propina, pero no todo. La decisión depende también de factores personales que no están en los datos. Un ROC-AUC mucho más alto con estas variables sería una señal de fuga de información, no de un mejor modelo.
- La importancia de cada variable se muestra en la sección 13 del notebook.

*Todas las métricas están en `fase-1/modelo/metricas.json`.*

### Reproducibilidad

El modelo se entrenó en Google Colab con Python 3.13, pandas 2.2.3, NumPy 2.1.3 y **scikit-learn 1.6.1**. Para cargar el archivo `.joblib` se debe usar la misma versión de scikit-learn (fijada en `requirements.txt`):

```python
import joblib
modelo = joblib.load("fase-1/modelo/modelo_propina_generosa.joblib")
probabilidad = modelo.predict_proba(X)[:, 1]   # X con las variables de la sección "Variables"
```

### Limitaciones

1. Solo aplica a viajes pagados con tarjeta; no se extiende a pagos en efectivo.

2. Solo enero de 2015: el comportamiento de propina puede cambiar según la temporada.

3. La propina depende de factores personales que no están en los datos (costumbres del pasajero, satisfacción con el servicio), lo que pone un límite a lo que cualquier modelo puede predecir con las características del viaje.

4. La ubicación viene como coordenadas y no como zonas; se aproxima con distancias a puntos de referencia.

## 5. Fase 2 – Scripts y Docker

El modelo de la Fase 1 se convirtió en una aplicación de línea de comandos que entrena y predice sin abrir el notebook. Las instrucciones completas, las correcciones respecto a la Fase 1, los resultados y la evidencia están en [`fase-2/README.md`](fase-2/README.md). La versión entregada es la etiqueta de Git **`entrega-2`**.

| Entregable | Archivo |
|---|---|
| Entrenamiento | `fase-2/train.py` |
| Predicción | `fase-2/predict.py` |
| Contenedor | `fase-2/Dockerfile` y `fase-2/.dockerignore` |
| Versiones del modelo | `fase-2/models/v1` y `fase-2/models/v2`, cada una con `modelo.joblib`, `metrics.json` y `metadata.json` |
| Pruebas | `fase-2/tests/` (pytest), también corridas por GitHub Actions en cada cambio |

Uso rápido (desde `fase-2`, Python 3.13):

```bash
pip install -r requirements.txt
python train.py --data data/yellow_tripdata_2015-01.csv --target propina_generosa --output-dir models --version v3 --seed 42
python predict.py --model models/v1/modelo.joblib --input data/ejemplo_prediccion.csv --output outputs/predicciones.csv
python -m pytest -v
```

## 6. Fase 3 – API REST

La API consulta el modelo y entrena versiones nuevas por HTTP, reutilizando el código y las versiones de la Fase 2. Detalles, ejemplos y evidencia en [`fase-3/README.md`](fase-3/README.md). La versión entregada de las fases 3 y 4 es la etiqueta de Git **`entrega-3`**.

| Operación | Qué hace |
| --- | --- |
| `GET /health` | La API está en ejecución; versión configurada y disponibles. |
| `POST /predict` | Un viaje en JSON → `prediccion` (0/1), probabilidad y `version`. Entradas inválidas → 422 con la variable; modelo no disponible → 503. |
| `POST /train` | Entrena con la configuración de la Fase 2 y guarda una versión nueva (`v3`, ...) sin tocar las anteriores. |

Uso rápido (desde la raíz):

```bash
docker build -f fase-3/Dockerfile -t nyc-taxi-propinas:fase3 .
docker run --rm -p 8000:8000 -v "${PWD}/fase-2/data:/app/data:ro" -v "${PWD}/fase-2/models:/app/models" nyc-taxi-propinas:fase3
python fase-3/cliente.py
```

La versión activa se elige con la variable `MODELO_VERSION` (por defecto `v2`).

## 7. Fase 4 – Monitoreo

Cada llamada a `/predict` (también las rechazadas) queda en un CSV con fecha y hora, código HTTP, versión y predicción; `monitoreo.py` calcula el total de solicitudes y el porcentaje de fallidas. El reporte, las versiones `v1`/`v2` y la política de reentrenamiento están en [`fase-4/README.md`](fase-4/README.md).

```bash
docker build -f fase-4/Dockerfile -t nyc-taxi-propinas:fase4 .
docker run --rm -p 8000:8000 -v "${PWD}/fase-2/models:/app/models" -v "${PWD}/fase-4/logs:/app/logs" nyc-taxi-propinas:fase4
python fase-4/monitoreo.py
```

