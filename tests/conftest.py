"""Shared test setup: headless plotting."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")  # headless plotting in tests
