# Fase 4 – API de la Fase 3 con registro de solicitudes y script de monitoreo.
# Se construye desde la RAÍZ del repositorio:
#   docker build -f fase-4/Dockerfile -t nyc-taxi-propinas:fase4 .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY fase-3/requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1000 app

# Fase 2: lógica del modelo y versiones guardadas
COPY --chown=app:app fase-2/propinas/ propinas/
COPY --chown=app:app fase-2/train.py fase-2/predict.py ./
COPY --chown=app:app fase-2/models/ models/
COPY --chown=app:app fase-2/tests/conftest.py tests_fase2/conftest.py
# Fase 3: la API (sin cambios) y sus fixtures de prueba
COPY --chown=app:app fase-3/api.py fase-3/cliente.py ./
COPY --chown=app:app fase-3/tests/conftest.py tests_fase3/conftest.py
COPY --chown=app:app fase-3/data/*.json data/
# Fase 4: registro, monitoreo y pruebas
COPY --chown=app:app fase-4/api_registro.py fase-4/registro.py fase-4/monitoreo.py ./
COPY --chown=app:app fase-4/tests/ tests/
RUN mkdir -p data models logs && chown -R app:app /app

ARG GIT_COMMIT=""
ENV GIT_COMMIT=${GIT_COMMIT} \
    MODELOS_DIR=/app/models \
    MODELO_VERSION=v2 \
    DATOS_ENTRENAMIENTO=/app/data/yellow_tripdata_2015-01.csv \
    REGISTRO_PATH=/app/logs/registro_predicciones.csv

USER app
EXPOSE 8000

# El registro queda en /app/logs: móntenlo (-v) para que se conserve al cerrar el contenedor
CMD ["uvicorn", "api_registro:app", "--host", "0.0.0.0", "--port", "8000"]
