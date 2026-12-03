"""Fixtures: una versión pequeña del modelo entrenada con datos sintéticos.

No se usan los modelos reales de models/ ni el CSV de 2 GB: se reutiliza el
generador de viajes sintéticos de las pruebas de la Fase 2 y se entrena en una
carpeta temporal (unos segundos), así las pruebas no dependen de datos externos.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
EJEMPLO = RAIZ / "data" / "ejemplo_viaje.json"

import api  # noqa: E402  (agrega fase-2 al path si hace falta)


def _generador_fase2():
    for base in (RAIZ.parent / "fase-2" / "tests", RAIZ / "tests_fase2"):
        ruta = base / "conftest.py"
        if ruta.is_file():
            spec = importlib.util.spec_from_file_location("datos_sinteticos_fase2", ruta)
            modulo = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(modulo)
            return modulo.generar_viajes
    raise RuntimeError("No se encontró el generador de datos sintéticos de la Fase 2")


@pytest.fixture(scope="session")
def csv_sintetico(tmp_path_factory) -> Path:
    ruta = tmp_path_factory.mktemp("datos") / "viajes_sinteticos.csv"
    _generador_fase2()(n=3000).to_csv(ruta, index=False)
    return ruta


@pytest.fixture(scope="session")
def carpeta_modelos(tmp_path_factory, csv_sintetico) -> Path:
    from propinas.entrenamiento import entrenar
    carpeta = tmp_path_factory.mktemp("models")
    entrenar(csv_sintetico, carpeta, version="v1", fraccion=1.0, max_iter=20, informar=lambda _: None)
    return carpeta


@pytest.fixture
def cliente(carpeta_modelos, csv_sintetico):
    from fastapi.testclient import TestClient
    config = api.Configuracion(modelos_dir=carpeta_modelos, version="v1", datos=csv_sintetico, fraccion=1.0)
    return TestClient(api.crear_app(config))


@pytest.fixture
def viaje() -> dict:
    return json.loads(EJEMPLO.read_text(encoding="utf-8"))


def pytest_configure(config):
    # Aviso interno de starlette (cliente de pruebas) con anyio reciente; no afecta a la API
    config.addinivalue_line("filterwarnings", "ignore:The anyio.abc.BlockingPortal alias is deprecated:DeprecationWarning")
