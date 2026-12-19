import importlib
import sys
import types
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient


class StubModel:
    def predict_proba(self, features):
        return [[0.05, 0.95]]

    def predict(self, features):
        return [1]


@pytest.fixture
def client(monkeypatch):
    model_files = {
        "email_xgboost.joblib",
        "multidataset_url_xgboost.joblib",
    }
    original_exists = Path.exists

    def model_exists(path):
        if path.name in model_files:
            return True
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", model_exists)
    monkeypatch.setattr(joblib, "load", lambda _path: StubModel())
    monkeypatch.setitem(sys.modules, "shap", types.ModuleType("shap"))

    for module_name in (
        "api.main",
        "api.routes.url",
        "api.routes.email",
        "api.routes.explain",
    ):
        sys.modules.pop(module_name, None)

    app = importlib.import_module("api.main").app

    with TestClient(app) as test_client:
        yield test_client

    for module_name in (
        "api.main",
        "api.routes.url",
        "api.routes.email",
        "api.routes.explain",
    ):
        sys.modules.pop(module_name, None)
