"""Pruebas de la API (Fase 3).

Las tres que pide la especificación:
  1. /health responde 200.
  2. Una entrada válida devuelve predicción y versión.
  3. Una entrada sin un campo obligatorio se rechaza (y el mensaje nombra el campo).
Además: tipo incompatible, valores nulos permitidos, modelo no disponible (503)
y /train guarda una versión nueva sin tocar las anteriores.
"""
import api


# --- 1. /health -------------------------------------------------------------------------
def test_1_health_responde_200(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["estado"] == "en ejecución"
    assert cuerpo["version_configurada"] == "v1" and cuerpo["modelo_disponible"] is True


# --- 2. Entrada válida ------------------------------------------------------------------
def test_2_entrada_valida_devuelve_prediccion_y_version(cliente, viaje):
    r = cliente.post("/predict", json=viaje)
    assert r.status_code == 200
    cuerpo = r.json()
    assert set(cuerpo) >= {"prediccion", "version"}
    assert cuerpo["prediccion"] in (0, 1)                       # clasificación: se devuelve la etiqueta
    assert cuerpo["version"] == "v1"
    assert 0 <= cuerpo["probabilidad_propina_generosa"] <= 1


# --- 3. Campo obligatorio ausente -------------------------------------------------------
def test_3_campo_obligatorio_ausente_se_rechaza(cliente, viaje):
    del viaje["fare_amount"]
    r = cliente.post("/predict", json=viaje)
    assert r.status_code == 422
    assert "fare_amount" in r.json()["error"]


# --- Pruebas adicionales ----------------------------------------------------------------
def test_tipo_incompatible_se_rechaza(cliente, viaje):
    r = cliente.post("/predict", json={**viaje, "trip_distance": "dos millas"})
    assert r.status_code == 422 and "trip_distance" in r.json()["error"]
    r = cliente.post("/predict", json={**viaje, "tpep_pickup_datetime": "ayer"})
    assert r.status_code == 422 and "tpep_pickup_datetime" in r.json()["error"]


def test_nulos_permitidos_se_imputan_como_en_la_fase_2(cliente, viaje):
    r = cliente.post("/predict", json={**viaje, "fare_amount": None, "VendorID": None,
                                       "pickup_latitude": None, "tpep_pickup_datetime": None})
    assert r.status_code == 200 and r.json()["prediccion"] in (0, 1)


def test_no_necesita_ni_usa_la_variable_objetivo(cliente, viaje):
    sin = cliente.post("/predict", json=viaje).json()
    con = cliente.post("/predict", json={**viaje, "propina_generosa": 1, "tip_amount": 99}).json()
    assert sin == con


def test_modelo_no_disponible_devuelve_503(carpeta_modelos, viaje):
    from fastapi.testclient import TestClient
    app = api.crear_app(api.Configuracion(modelos_dir=carpeta_modelos, version="v99"))
    with TestClient(app) as c:
        assert c.get("/health").json()["modelo_disponible"] is False
        r = c.post("/predict", json=viaje)
    assert r.status_code == 503 and "v99" in r.json()["error"] and "v1" in r.json()["error"]


def test_train_guarda_una_version_nueva_y_conserva_las_anteriores(cliente, carpeta_modelos):
    antes = (carpeta_modelos / "v1" / "modelo.joblib").read_bytes()
    r = cliente.post("/train", json={"version": "v-prueba"})
    assert r.status_code == 201
    assert r.json()["version"] == "v-prueba"
    assert sorted(p.name for p in (carpeta_modelos / "v-prueba").iterdir()) == \
        ["metadata.json", "metrics.json", "modelo.joblib"]
    assert (carpeta_modelos / "v1" / "modelo.joblib").read_bytes() == antes       # v1 intacta
    assert cliente.post("/train", json={"version": "v-prueba"}).status_code == 409  # no sobrescribe
