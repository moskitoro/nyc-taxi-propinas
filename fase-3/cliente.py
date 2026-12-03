"""Cliente de prueba: consulta /health y envía un viaje real del proyecto a /predict.

Uso (con la API corriendo):
    python cliente.py                                  # usa data/ejemplo_viaje.json
    python cliente.py --url http://localhost:8000 --input data/ejemplo_viaje.json
    python cliente.py --sin fare_amount                # quita una variable para ver el rechazo

Solo usa la librería estándar de Python.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def llamar(metodo: str, url: str, cuerpo: dict | None = None) -> tuple[int, dict]:
    datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
    peticion = urllib.request.Request(url, data=datos, method=metodo,
                                      headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(peticion, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:           # 4xx y 5xx también traen un JSON con el error
        return e.code, json.loads(e.read() or b"{}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Cliente de prueba de la API de propina generosa.")
    p.add_argument("--url", default="http://localhost:8000", help="Dirección de la API.")
    p.add_argument("--input", default=AQUI / "data" / "ejemplo_viaje.json", type=Path,
                   help="JSON con un viaje (las 13 variables del esquema).")
    p.add_argument("--sin", metavar="VARIABLE", help="Quita esta variable antes de enviar (prueba de validación).")
    args = p.parse_args(argv)

    try:
        estado, salud = llamar("GET", f"{args.url}/health")
    except urllib.error.URLError as e:
        print(f"No se pudo conectar con {args.url}: {e.reason}. ¿Está corriendo la API?")
        return 1
    print(f"GET  /health  -> {estado} {json.dumps(salud, ensure_ascii=False)}")

    viaje = json.loads(args.input.read_text(encoding="utf-8"))
    if args.sin:
        viaje.pop(args.sin, None)
    print(f"POST /predict <- {json.dumps(viaje, ensure_ascii=False)}")
    estado, respuesta = llamar("POST", f"{args.url}/predict", viaje)
    print(f"POST /predict -> {estado} {json.dumps(respuesta, ensure_ascii=False)}")
    return 0 if estado == 200 or args.sin else 1


if __name__ == "__main__":
    sys.exit(main())
