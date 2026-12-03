"""Fase 4 – La API de la Fase 3 con registro de cada llamada a /predict.

No cambia la API: la crea con crear_app() de fase-3/api.py y le agrega un
middleware que, cuando ya se conoce el resultado de /predict, escribe una fila
en el registro (incluidas las solicitudes rechazadas por validación, 422, y los
errores 503 o 500). La ruta de la Fase 3 deja en request.state la versión y la
predicción; si la solicitud se rechazó antes de llegar al modelo, quedan vacías.

    REGISTRO_PATH   archivo del registro (por defecto fase-4/logs/registro_predicciones.csv)
    (y las mismas variables de la Fase 3: MODELO_VERSION, MODELOS_DIR, ...)

Iniciar (desde fase-4):  uvicorn api_registro:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import Request

AQUI = Path(__file__).resolve().parent
try:
    import api as api_fase3                         # en Docker, api.py está junto a este archivo
except ModuleNotFoundError:
    sys.path.insert(0, str(AQUI.parent / "fase-3"))
    import api as api_fase3

from registro import RegistroCSV  # noqa: E402

RUTA_POR_DEFECTO = AQUI / "logs" / "registro_predicciones.csv"


def crear_app(config: api_fase3.Configuracion | None = None, ruta_registro: str | Path | None = None):
    app = api_fase3.crear_app(config)
    registro = RegistroCSV(ruta_registro or os.environ.get("REGISTRO_PATH") or RUTA_POR_DEFECTO)
    app.state.registro = registro

    @app.middleware("http")
    async def registrar_predicciones(request: Request, call_next):
        if not (request.method == "POST" and request.url.path == "/predict"):
            return await call_next(request)
        try:
            respuesta = await call_next(request)
        except Exception:                           # error inesperado: se registra como 500 y se propaga
            registro.registrar(500, getattr(request.state, "version", None))
            raise
        exito = 200 <= respuesta.status_code < 300
        registro.registrar(respuesta.status_code,
                           getattr(request.state, "version", None),
                           getattr(request.state, "prediccion", None) if exito else None)
        return respuesta

    return app


app = crear_app()
