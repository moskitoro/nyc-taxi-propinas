"""Fase 3 – API REST del modelo de propina generosa (taxis amarillos de Nueva York).

Operaciones:
    GET  /health    la API está en ejecución (y qué versión del modelo está configurada)
    POST /predict   un viaje en JSON -> predicción (0/1), probabilidad y versión usada
    POST /train     entrena una versión nueva con los datos y la configuración de la Fase 2

No copia la lógica del modelo: reutiliza el paquete `propinas` de la Fase 2
(lectura y validación del esquema, variables derivadas, Pipeline guardado,
versiones). Se configura con variables de entorno (ver README):

    MODELO_VERSION        versión que usa /predict (por defecto v2)
    MODELOS_DIR           carpeta con las versiones (por defecto fase-2/models)
    DATOS_ENTRENAMIENTO   CSV que usa /train (por defecto fase-2/data/yellow_tripdata_2015-01.csv)
    FRACCION_MUESTRA      fracción de viajes con tarjeta para /train (por defecto 0.05, como v1)
    SEMILLA               semilla de /train (por defecto 42)

Iniciar (desde fase-3):  uvicorn api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

# --- Reutilizar el código de la Fase 2 -------------------------------------------------
# En Docker el paquete `propinas` se copia junto a este archivo; en local se toma de fase-2/.
AQUI = Path(__file__).resolve().parent
FASE2 = AQUI.parent / "fase-2"
try:
    import propinas  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(FASE2))

from propinas.datos import ETIQUETAS, OBJETIVO, TIPOS_ENTRADA  # noqa: E402
from propinas.prediccion import predecir  # noqa: E402
from propinas.versiones import (ARCHIVO_MODELO, cargar_modelo, listar_versiones,  # noqa: E402
                                validar_identificador)

RAIZ_DATOS = AQUI if (AQUI / "propinas").is_dir() else FASE2      # /app en Docker, fase-2 en local
VERSION_POR_DEFECTO = "v2"

# Nombres de las variables en el JSON: los mismos del CSV con que se entrenó
# (VendorID y RateCodeID con mayúsculas, como en el archivo de la NYC TLC).
NOMBRE_JSON = {"vendorid": "VendorID", "ratecodeid": "RateCodeID"}
CAMPOS = [NOMBRE_JSON.get(c, c) for c in TIPOS_ENTRADA]
DESCRIPCION = {NOMBRE_JSON.get(c, c): t for c, t in TIPOS_ENTRADA.items()}


class Configuracion:
    """Se lee de las variables de entorno al crear la app."""

    def __init__(self, modelos_dir=None, version=None, datos=None, fraccion=None, semilla=None):
        self.modelos_dir = Path(modelos_dir or os.environ.get("MODELOS_DIR") or RAIZ_DATOS / "models")
        self.version = version or os.environ.get("MODELO_VERSION") or VERSION_POR_DEFECTO
        self.datos = Path(datos or os.environ.get("DATOS_ENTRENAMIENTO")
                          or RAIZ_DATOS / "data" / "yellow_tripdata_2015-01.csv")
        self.fraccion = float(fraccion or os.environ.get("FRACCION_MUESTRA") or 0.05)
        self.semilla = int(semilla if semilla is not None else os.environ.get("SEMILLA", 42))


# --- Esquema de entrada ------------------------------------------------------------------
class Viaje(BaseModel):
    """Un viaje. Todas las claves son obligatorias; el valor puede ser null (dato faltante).

    Tipos estrictos: un número se envía como número ("10.5" en texto se rechaza) y una
    fecha como texto AAAA-MM-DD HH:MM:SS. Claves adicionales (por ejemplo la propina o
    la variable objetivo) se ignoran: la predicción no las necesita.
    """
    model_config = ConfigDict(strict=True, extra="ignore", json_schema_extra={"examples": [{
        "VendorID": 2, "tpep_pickup_datetime": "2015-01-15 08:12:00",
        "tpep_dropoff_datetime": "2015-01-15 08:24:30", "passenger_count": 1, "trip_distance": 1.8,
        "pickup_longitude": -73.9857, "pickup_latitude": 40.7484, "RateCodeID": 1,
        "dropoff_longitude": -73.9712, "dropoff_latitude": 40.7644,
        "fare_amount": 10.0, "extra": 0.0, "tolls_amount": 0.0}]})

    VendorID: Optional[int] = Field(description=DESCRIPCION["VendorID"])
    tpep_pickup_datetime: Optional[str] = Field(description=DESCRIPCION["tpep_pickup_datetime"])
    tpep_dropoff_datetime: Optional[str] = Field(description=DESCRIPCION["tpep_dropoff_datetime"])
    passenger_count: Optional[int] = Field(description=DESCRIPCION["passenger_count"])
    trip_distance: Optional[float] = Field(description=DESCRIPCION["trip_distance"])
    pickup_longitude: Optional[float] = Field(description=DESCRIPCION["pickup_longitude"])
    pickup_latitude: Optional[float] = Field(description=DESCRIPCION["pickup_latitude"])
    RateCodeID: Optional[int] = Field(description=DESCRIPCION["RateCodeID"])
    dropoff_longitude: Optional[float] = Field(description=DESCRIPCION["dropoff_longitude"])
    dropoff_latitude: Optional[float] = Field(description=DESCRIPCION["dropoff_latitude"])
    fare_amount: Optional[float] = Field(description=DESCRIPCION["fare_amount"])
    extra: Optional[float] = Field(description=DESCRIPCION["extra"])
    tolls_amount: Optional[float] = Field(description=DESCRIPCION["tolls_amount"])

    @field_validator("tpep_pickup_datetime", "tpep_dropoff_datetime")
    @classmethod
    def fecha_valida(cls, valor):
        if valor is not None and pd.isna(pd.to_datetime(valor, errors="coerce", format="ISO8601")):
            raise ValueError("no es una fecha válida")
        return valor

    def a_tabla(self) -> pd.DataFrame:
        """Tabla de una fila con las columnas en el orden del esquema (null -> NaN)."""
        return pd.DataFrame([self.model_dump()], columns=CAMPOS)


class PeticionEntrenamiento(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Optional[str] = Field(None, description="Identificador de la versión nueva. "
                                   "Si se omite, se usa el siguiente libre (v3, v4, ...).")


class ModeloNoDisponible(Exception):
    pass


# --- Aplicación --------------------------------------------------------------------------
def crear_app(config: Configuracion | None = None) -> FastAPI:
    config = config or Configuracion()
    app = FastAPI(title="Propina generosa – taxis de Nueva York",
                  description="Fase 3 del Proyecto Integrado de Modelos y Simulación de Sistemas I (UdeA). "
                              "prediccion: 1 = propina >= 20 % de la tarifa, 0 = menor.",
                  version="3.0")
    app.state.config = config
    cache: dict[str, tuple] = {}
    candado_entrenamiento = threading.Lock()

    def modelo(version: str):
        """Carga la versión una vez y la guarda en memoria (verifica el sha256 de metadata.json)."""
        ruta = config.modelos_dir / version / ARCHIVO_MODELO
        if not ruta.is_file():
            disponibles = listar_versiones(config.modelos_dir)
            raise ModeloNoDisponible(
                f"La versión configurada '{version}' no existe en {config.modelos_dir}. "
                f"Versiones disponibles: {', '.join(disponibles) or 'ninguna'}. "
                "Cambie MODELO_VERSION y reinicie la API.")
        mtime = ruta.stat().st_mtime
        if version not in cache or cache[version][2] != mtime:
            try:
                pipe, meta = cargar_modelo(ruta)
            except (OSError, ValueError) as e:
                raise ModeloNoDisponible(f"No se pudo cargar la versión '{version}': {e}") from None
            cache[version] = (pipe, meta, mtime)
        return cache[version][0]

    @app.exception_handler(RequestValidationError)
    async def error_validacion(request: Request, exc: RequestValidationError):
        """422 con un mensaje que nombra la variable que falta o tiene un tipo incompatible."""
        problemas = []
        for e in exc.errors():
            loc = [str(p) for p in e.get("loc", []) if p != "body"]
            campo = loc[0] if loc else None
            if e["type"] == "missing" and campo:
                problemas.append(f"Falta la variable obligatoria '{campo}'.")
            elif e["type"] in ("model_attributes_type", "dict_type", "json_invalid") or not campo:
                problemas.append("El cuerpo debe ser un objeto JSON con las variables del viaje "
                                 f"({', '.join(CAMPOS)}).")
            elif e["type"] == "extra_forbidden":
                problemas.append(f"La clave '{campo}' no se reconoce.")
            else:
                esperado = DESCRIPCION.get(campo, "otro tipo")
                problemas.append(f"La variable '{campo}' debe ser {esperado} o null; "
                                 f"se recibió {e.get('input')!r}.")
        problemas = list(dict.fromkeys(problemas))          # sin repetidos, en orden
        return JSONResponse(status_code=422, content={"error": " ".join(problemas), "detalle": problemas})

    @app.exception_handler(ModeloNoDisponible)
    async def sin_modelo(request: Request, exc: ModeloNoDisponible):
        return JSONResponse(status_code=503, content={"error": str(exc)})

    @app.get("/health")
    def health():
        disponibles = listar_versiones(config.modelos_dir)
        return {"estado": "en ejecución", "version_configurada": config.version,
                "modelo_disponible": config.version in disponibles,
                "versiones_disponibles": disponibles}

    @app.post("/predict")
    def predict(viaje: Viaje, request: Request):
        version = config.version
        resultado = predecir(modelo(version), viaje.a_tabla()).iloc[0]
        prediccion = int(resultado["prediccion"])
        request.state.version, request.state.prediccion = version, prediccion     # lo usa la Fase 4
        return {"prediccion": prediccion,
                "significado": ETIQUETAS[prediccion],
                "probabilidad_propina_generosa": float(resultado["probabilidad_propina_generosa"]),
                "version": version}

    @app.post("/train", status_code=201)
    def train(peticion: Optional[PeticionEntrenamiento] = Body(None)):
        from propinas.entrenamiento import entrenar          # import pesado solo al entrenar
        version = peticion.version if peticion and peticion.version else None
        if version:
            try:
                validar_identificador(version)
            except ValueError as e:
                return JSONResponse(status_code=422, content={"error": str(e)})
        if not config.datos.is_file():
            return JSONResponse(status_code=503, content={
                "error": f"No está el archivo de datos {config.datos}. Descárguelo como indica el README "
                         "de la Fase 2 o indique otro con DATOS_ENTRENAMIENTO."})
        if not candado_entrenamiento.acquire(blocking=False):
            return JSONResponse(status_code=409, content={"error": "Ya hay un entrenamiento en curso."})
        try:
            r = entrenar(config.datos, carpeta_salida=config.modelos_dir, version=version, objetivo=OBJETIVO,
                         semilla=config.semilla, fraccion=config.fraccion,
                         comando=f"POST /train (fraccion={config.fraccion}, semilla={config.semilla})")
        except ValueError as e:
            return JSONResponse(status_code=409 if "ya existe" in str(e) else 422, content={"error": str(e)})
        finally:
            candado_entrenamiento.release()
        return {"version": r.version,
                "carpeta": r.rutas["modelo"].parent.as_posix(),
                "archivos": sorted(p.name for p in r.rutas["modelo"].parent.iterdir()),
                "roc_auc_prueba": r.metricas["modelo"]["prueba"]["roc_auc"],
                "version_activa": config.version,
                "nota": "La API sigue prediciendo con la versión activa. Para usar la nueva, "
                        f"inicie la API con MODELO_VERSION={r.version}."}

    return app


app = crear_app()
