"""ResFlow-ESMDA | SI reservoir simulation and synthetic twin experiments."""
import os

__version__ = "2.5.0"

# Small batched systems benefit from a single BLAS thread.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

DAY = 86400.0
MPA = 1e6
MD = 9.869233e-16
