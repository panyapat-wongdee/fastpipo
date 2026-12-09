"""Shared code of the benchmark suite and the golden tests.

`timing`, `report` and `synthetic` need only NumPy. `references` imports SAHI and shapely, `models` loads SAHI and
Ultralytics models lazily; import them only where needed.
"""
