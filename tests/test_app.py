"""Проверка интерфейса: разделы открываются, объекты добавляются, результаты считаются.

Пропускается, если Streamlit не установлен.
"""

import pandas as pd
import pytest

from .conftest import ROOT

testing = pytest.importorskip("streamlit.testing.v1")

EXAMPLE = pd.read_csv(ROOT / "data" / "candidates_example.csv", index_col="row_id").loc[338]


def start():
    at = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    return at


def test_home_page():
    at = start()
    assert at.session_state["page"] == "Главная"
    assert any("Цель" in str(m.value) for m in at.markdown)


def test_input_and_results():
    at = start()
    at.sidebar.radio[0].set_value("Ввод месторождений").run()
    assert not at.exception

    at.button(key="add_example").click().run()
    assert len(at.session_state["fields"]) == 5

    # ручной ввод одного объекта
    at.text_input(key="in_name").input("Проверочный объект")
    for col in ["Tectonic regime", "Hydrocarbon type", "Reservoir status", "Structural setting",
                "Reservoir period", "Lithology"]:
        at.selectbox(key=f"in_{col}").set_value(EXAMPLE[col])
    for col in ["Depth", "Thickness (gross average ft)", "Thickness (net pay average ft)", "Porosity", "Permeability"]:
        at.number_input(key=f"in_{col}").set_value(float(EXAMPLE[col]))
    at.button(key="add_field").click().run()
    assert not at.exception
    assert len(at.session_state["fields"]) == 6
    assert at.session_state["fields"][-1]["Object"] == "Проверочный объект"

    # веса: изменение не применяется до «Обновить результаты», сброс возвращает значения по умолчанию
    at.slider(key="w_kh").set_value(80).run()
    assert at.session_state["weights"]["kh"] == 80 and at.session_state["applied"]["kh"] == 30
    at.button(key="refresh").click().run()
    assert not at.exception
    assert at.session_state["page"] == "Результаты" and at.session_state["applied"]["kh"] == 80
    assert any("Приоритет" in str(m.label) for m in at.metric)
    at.button(key="reset_weights").click().run()
    assert at.session_state["weights"]["kh"] == 30

    # вид для телефона и выбор объекта в работах ГРР
    at.radio(key="view").set_value("Телефон").run()
    assert not at.exception
    box = at.selectbox(key="works_object")
    box.select_index(len(box.options) - 1).run()
    assert not at.exception
