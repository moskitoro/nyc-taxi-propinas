# Fase 3 – API REST del modelo de propina generosa.
# Se construye desde la RAÍZ del repositorio (reutiliza el código y los modelos de la Fase 2):
#   docker build -f fase-3/Dockerfile -t nyc-taxi-propinas:fase3 .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY fase-3/requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1000 app

# Lógica del modelo (Fase 2), sin copiarla a mano: el mismo paquete `propinas`
COPY --chown=app:app fase-2/propinas/ propinas/
COPY --chown=app:app fase-2/train.py fase-2/predict.py ./
COPY --chown=app:app fase-2/models/ models/
# Generador de datos sintéticos de las pruebas de la Fase 2 (lo usan las pruebas de la API)
COPY --chown=app:app fase-2/tests/conftest.py tests_fase2/conftest.py
# API, cliente, pruebas y ejemplo
COPY --chown=app:app fase-3/api.py fase-3/cliente.py ./
COPY --chown=app:app fase-3/tests/ tests/
COPY --chown=app:app fase-3/data/*.json data/
RUN mkdir -p data models && chown -R app:app /app

ARG GIT_COMMIT=""
ENV GIT_COMMIT=${GIT_COMMIT} \
    MODELOS_DIR=/app/models \
    MODELO_VERSION=v2 \
    DATOS_ENTRENAMIENTO=/app/data/yellow_tripdata_2015-01.csv

USER app
EXPOSE 8000

# Escucha en 0.0.0.0 para que se pueda llegar desde fuera del contenedor (-p 8000:8000)
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
