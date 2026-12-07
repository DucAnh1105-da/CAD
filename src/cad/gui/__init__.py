"""Desktop interface for the CAD meshing application."""

from __future__ import annotations

__all__ = ["MainWindow", "main"]


def __getattr__(name: str):
    """Load the full application only when its public entry points are used."""
    if name in __all__:
        from .main_window import MainWindow, main

        return {"MainWindow": MainWindow, "main": main}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
