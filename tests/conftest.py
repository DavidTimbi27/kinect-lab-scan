"""Ejecuta las pruebas de Open3D con un hilo para repetir el muestreo."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
