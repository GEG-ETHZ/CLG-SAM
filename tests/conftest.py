"""Shared test setup: headless plotting and the ``rust_engine`` marker."""

import os

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")  # headless plotting in tests

try:
    import clg_sam_rust_engine  # noqa: F401
except ImportError:
    RUST_ENGINE_BUILT = False
else:
    RUST_ENGINE_BUILT = True


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "rust_engine: the test runs the Rust engine")


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip tests marked ``rust_engine`` when the Rust engine is not built.

    In CI (the ``CI`` environment variable is set, as on GitHub Actions) they run and fail
    instead, so a broken engine build cannot pass as skipped tests.
    """
    if item.get_closest_marker("rust_engine") and not RUST_ENGINE_BUILT and not os.environ.get("CI"):
        pytest.skip("Rust engine not built: run uv sync with the rust dependency group")
