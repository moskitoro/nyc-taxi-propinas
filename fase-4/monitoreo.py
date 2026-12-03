"""Lee el registro de /predict y muestra dos métricas de operación:
total de solicitudes y porcentaje de solicitudes fallidas (HTTP 4xx o 5xx).

Uso (desde fase-4):
    python monitoreo.py                                   # logs/registro_predicciones.csv
    python monitoreo.py --registro logs/registro_muestra.csv

Estas métricas describen el funcionamiento del servicio, no la calidad del
modelo: para eso se necesitaría la propina real de cada viaje.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def calcular(ruta: str | Path) -> dict:
    ruta = Path(ruta)
    filas = []
    if ruta.is_file():
        with open(ruta, newline="", encoding="utf-8") as f:
            filas = [fila for fila in csv.DictReader(f) if (fila.get("estado_http") or "").strip()]
    total = len(filas)
    fallidas = sum(1 for f in filas if 400 <= int(f["estado_http"]) <= 599)
    return {"total": total, "fallidas": fallidas,
            "porcentaje_fallos": round(100 * fallidas / total, 1) if total else None,
            "por_estado": dict(sorted(Counter(f["estado_http"] for f in filas).items())),
            "por_version": dict(sorted(Counter(f["version"] for f in filas if f["version"]).items()))}


def formatear(m: dict) -> str:
    if m["total"] == 0:
        return "Total de solicitudes: 0\nPorcentaje de solicitudes fallidas: sin solicitudes"
    pct = f"{m['porcentaje_fallos']:.1f}".replace(".", ",")
    lineas = [f"Total de solicitudes: {m['total']}",
              f"Porcentaje de solicitudes fallidas: {pct} % ({m['fallidas']} de {m['total']})",
              "Por código HTTP: " + ", ".join(f"{k}: {v}" for k, v in m["por_estado"].items())]
    if m["por_version"]:
        lineas.append("Versión que predijo: " + ", ".join(f"{k}: {v}" for k, v in m["por_version"].items()))
    return "\n".join(lineas)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Métricas de operación del registro de /predict.")
    p.add_argument("--registro", type=Path,
                   default=Path(os.environ.get("REGISTRO_PATH") or AQUI / "logs" / "registro_predicciones.csv"),
                   help="CSV del registro (por defecto logs/registro_predicciones.csv).")
    args = p.parse_args(argv)
    if not args.registro.is_file():
        print(f"(No existe {args.registro}: se toma como registro vacío)")
    print(formatear(calcular(args.registro)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
