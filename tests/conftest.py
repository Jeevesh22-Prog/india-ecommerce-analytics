"""Shared fixtures. Tests run on the real Kaggle file if present, otherwise on the synthetic sample."""

import pytest

from analytics.db import Analytics


@pytest.fixture(scope="session")
def a():
    return Analytics()
