"""Shared pytest setup.

Every test gets a throwaway application-data directory.  Without this,
``RecordController`` writes its disk-backed Recent-Projects MRU into the
developer's real ``~/Library/Application Support/TFLiteTraining`` file — which
is exactly how a test-suite run leaked four ``/private/var/folders/.../ws.tmproj``
rows into the live launcher.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def isolate_app_data(tmp_path_factory, monkeypatch):
    """Point app data at a per-test temp dir; allow temp project roots.

    ``TFLITE_ALLOW_TEMP_PROJECTS`` keeps projects that a test deliberately
    creates under ``pytest``'s temp tree in the MRU for assertions.  Production
    leaves it unset, so ephemeral OS paths are pruned automatically.
    """
    app_root = tmp_path_factory.mktemp("aioscout-appdata")
    monkeypatch.setenv("TFLITE_TRAINING_DATA_DIR", str(app_root))
    monkeypatch.setenv("TFLITE_ALLOW_TEMP_PROJECTS", "1")
    yield app_root
