"""Проверка, что приложение запускается и считает пример. Пропускается, если Streamlit не установлен."""

import pytest

from .conftest import ROOT

testing = pytest.importorskip("streamlit.testing.v1")


def test_app_runs_and_ranks():
    at = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("Приоритет" in str(m.label) for m in at.metric)
    submit = [b for b in at.button if "Определить" in str(b.label)]
    submit[0].click().run()
    assert not at.exception
    assert any(m.label == "Кластер" for m in at.metric)
