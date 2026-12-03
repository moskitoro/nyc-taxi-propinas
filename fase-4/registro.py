"""Registro de las solicitudes a /predict en un CSV (una fila por llamada).

Columnas: fecha_hora, estado_http, version, prediccion
- En un error, prediccion queda vacía; si no se llegó a usar el modelo, version también.
- El archivo se abre en modo de agregar: el historial se conserva entre ejecuciones.
- El encabezado se escribe solo al crear el archivo.
"""
from __future__ import annotations

import csv
import threading
from datetime import datetime
from pathlib import Path

COLUMNAS = ["fecha_hora", "estado_http", "version", "prediccion"]


class RegistroCSV:
    def __init__(self, ruta: str | Path):
        self.ruta = Path(ruta)
        self._candado = threading.Lock()           # varias solicitudes a la vez no mezclan filas

    def registrar(self, estado_http: int, version: str | None = None, prediccion: int | None = None,
                  fecha_hora: datetime | None = None) -> None:
        fila = {"fecha_hora": (fecha_hora or datetime.now()).isoformat(timespec="seconds"),
                "estado_http": int(estado_http),
                "version": version or "",
                "prediccion": "" if prediccion is None else prediccion}
        with self._candado:
            self.ruta.parent.mkdir(parents=True, exist_ok=True)
            nuevo = not self.ruta.is_file() or self.ruta.stat().st_size == 0
            with open(self.ruta, "a", newline="", encoding="utf-8") as f:
                escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
                if nuevo:
                    escritor.writeheader()
                escritor.writerow(fila)
