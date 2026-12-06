"""Core CAD meshing package.

The GUI is imported only when the application entry point is called, allowing
geometry, mesh validation and exporters to be used without starting Qt.
"""


def main() -> int:
    from cad.gui.main_window import main as run_gui

    return run_gui()


__all__ = ["main"]
