"""Pruebas de la Fase 4: registro de /predict y script de monitoreo."""
import csv

import pytest
from fastapi.testclient import TestClient

import api_registro
import monitoreo
from registro import COLUMNAS


@pytest.fixture
def app_y_registro(tmp_path, carpeta_modelos, csv_sintetico):
    ruta = tmp_path / "logs" / "registro.csv"
    config = api_registro.api_fase3.Configuracion(modelos_dir=carpeta_modelos, version="v1", datos=csv_sintetico)
    return TestClient(api_registro.crear_app(config, ruta)), ruta


def leer(ruta):
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_ensayo_de_la_especificacion_dos_validas_y_una_invalida(app_y_registro, viaje):
    cliente, ruta = app_y_registro
    assert cliente.post("/predict", json=viaje).status_code == 200
    assert cliente.post("/predict", json={**viaje, "trip_distance": 5.0}).status_code == 200
    sin_tarifa = {k: v for k, v in viaje.items() if k != "fare_amount"}
    assert cliente.post("/predict", json=sin_tarifa).status_code == 422

    filas = leer(ruta)
    assert len(filas) == 3                                   # una fila por intento, también el rechazado
    assert list(filas[0]) == COLUMNAS
    assert [f["estado_http"] for f in filas] == ["200", "200", "422"]
    assert filas[0]["version"] == "v1" and filas[0]["prediccion"] in ("0", "1")
    assert filas[2]["version"] == "" and filas[2]["prediccion"] == ""

    m = monitoreo.calcular(ruta)
    assert m["total"] == 3 and m["fallidas"] == 1 and m["porcentaje_fallos"] == 33.3
    assert "33,3 %" in monitoreo.formatear(m)


def test_health_y_train_no_se_registran(app_y_registro):
    cliente, ruta = app_y_registro
    cliente.get("/health")
    assert not ruta.exists()


def test_modelo_no_disponible_se_registra_como_503(tmp_path, carpeta_modelos, viaje):
    ruta = tmp_path / "registro.csv"
    config = api_registro.api_fase3.Configuracion(modelos_dir=carpeta_modelos, version="no-existe")
    cliente = TestClient(api_registro.crear_app(config, ruta))
    assert cliente.post("/predict", json=viaje).status_code == 503
    assert leer(ruta)[0]["estado_http"] == "503"


def test_el_historial_se_conserva_entre_ejecuciones(tmp_path, carpeta_modelos, viaje):
    ruta = tmp_path / "registro.csv"
    for _ in range(2):                                       # dos "arranques" de la API
        config = api_registro.api_fase3.Configuracion(modelos_dir=carpeta_modelos, version="v1")
        TestClient(api_registro.crear_app(config, ruta)).post("/predict", json=viaje)
    filas = leer(ruta)
    assert len(filas) == 2
    assert open(ruta, encoding="utf-8").read().count("fecha_hora") == 1   # un solo encabezado


def test_registro_vacio_o_inexistente(tmp_path, capsys):
    assert monitoreo.calcular(tmp_path / "no_existe.csv")["total"] == 0
    vacio = tmp_path / "vacio.csv"
    vacio.write_text(",".join(COLUMNAS) + "\n", encoding="utf-8")
    monitoreo.main(["--registro", str(vacio)])
    salida = capsys.readouterr().out
    assert "Total de solicitudes: 0" in salida and "sin solicitudes" in salida
