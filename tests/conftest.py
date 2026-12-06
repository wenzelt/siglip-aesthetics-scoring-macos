from __future__ import annotations

import pytest

from tests.helpers import FakeModel, FakePreprocessor


@pytest.fixture
def fake_model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def fake_preprocessor() -> FakePreprocessor:
    return FakePreprocessor()
