"""Fixtures de la Fase 4: reutiliza las de la Fase 3 (modelo pequeño con datos sintéticos)."""
import importlib.util
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import api_registro  # noqa: E402,F401  (agrega fase-3 y fase-2 al path si hace falta)

for ruta in (RAIZ.parent / "fase-3" / "tests" / "conftest.py", RAIZ / "tests_fase3" / "conftest.py"):
    if ruta.is_file():
        spec = importlib.util.spec_from_file_location("fixtures_fase3", ruta)
        _fase3 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_fase3)
        break
else:
    raise RuntimeError("No se encontraron las fixtures de la Fase 3")

csv_sintetico = _fase3.csv_sintetico
carpeta_modelos = _fase3.carpeta_modelos
viaje = _fase3.viaje


def pytest_configure(config):
    # Aviso interno de starlette (cliente de pruebas) con anyio reciente; no afecta a la API
    config.addinivalue_line("filterwarnings", "ignore:The anyio.abc.BlockingPortal alias is deprecated:DeprecationWarning")
