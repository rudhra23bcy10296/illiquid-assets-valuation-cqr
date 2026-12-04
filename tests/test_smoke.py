"""Initial environment smoke test."""

import importlib


def test_pinned_dependencies_importable() -> None:
    """Verify all pinned scientific and test libraries import cleanly."""
    for module_name in ("numpy", "pandas", "sklearn", "scipy", "matplotlib", "pytest"):
        assert importlib.import_module(module_name) is not None
