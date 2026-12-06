"""Пользовательские сценарии в интерфейсе: ввод, загрузка примера, пересчёт, веса, удаление.

Пропускается, если Streamlit не установлен.
"""

import pandas as pd
import pytest

from .conftest import ROOT

testing = pytest.importorskip("streamlit.testing.v1")

EXAMPLE = pd.read_csv(ROOT / "data" / "candidates_example.csv", index_col="row_id").loc[338]
CATEGORICAL = ["Tectonic regime", "Hydrocarbon type", "Reservoir status", "Structural setting", "Reservoir period",
               "Lithology"]
NUMERIC = ["Depth", "Thickness (gross average ft)", "Thickness (net pay average ft)", "Porosity", "Permeability"]


def start():
    at = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    return at


def open_page(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception and at.session_state["page"] == page


def texts(elements):
    return " ".join(str(e.value) for e in elements)


def test_home_page():
    at = start()
    assert at.session_state["page"] == "Главная"
    assert "Цель" in texts(at.markdown) and "гипотезами" in texts(at.markdown)
    assert "экономическ" not in texts(at.markdown).lower()


def test_results_before_calculation_and_empty_refresh():
    at = start()
    open_page(at, "Результаты")
    assert "ещё не рассчитаны" in texts(at.info)
    at.button(key="refresh_results").click().run()  # список пуст: возврат к вводу с предупреждением
    assert at.session_state["page"] == "Ввод месторождений" and "пуст" in texts(at.warning)


def test_manual_input_scenario():
    at = start()
    open_page(at, "Ввод месторождений")

    # незаполненная форма: объект не добавляется, введённые значения остаются
    at.text_input(key="in_name").input("Проверочный объект")
    at.number_input(key="in_Depth").set_value(3900.0)
    at.button(key="add_field").click().run()
    assert at.session_state["fields"] == [] and "не добавлено" in texts(at.error)
    assert at.session_state["in_Depth"] == 3900.0

    # «Очистить форму» сбрасывает поля
    at.button(key="clear_form").click().run()
    assert at.session_state["in_Depth"] is None and at.session_state["in_name"] == ""

    # заполненная форма: объект добавлен, форма очищена, результаты ещё не пересчитаны
    at.text_input(key="in_name").input("Проверочный объект")
    for col in CATEGORICAL:
        at.selectbox(key=f"in_{col}").set_value(EXAMPLE[col])
    for col in NUMERIC:
        at.number_input(key=f"in_{col}").set_value(float(EXAMPLE[col]))
    at.button(key="add_field").click().run()
    assert not at.exception
    assert [r["Object"] for r in at.session_state["fields"]] == ["Проверочный объект"]
    assert at.session_state["in_Lithology"] is None and at.session_state["in_Depth"] is None
    assert "Обновить результаты" in texts(at.success) and at.session_state["report"] is None


def test_new_category_value_appears_in_suggestions():
    at = start()
    open_page(at, "Ввод месторождений")
    record = {"Object": "Новый", **{c: EXAMPLE[c] for c in CATEGORICAL + NUMERIC}, "Lithology": "TEST ROCK"}
    at.session_state["fields"] = [record]
    at.run()
    assert "TEST ROCK" in at.selectbox(key="in_Lithology").options


def test_refresh_staleness_weights_and_list():
    at = start()
    open_page(at, "Ввод месторождений")
    at.button(key="add_example").click().run()
    assert len(at.session_state["fields"]) == 5

    at.button(key="refresh").click().run()  # кнопка в меню слева
    assert not at.exception and at.session_state["page"] == "Результаты"
    assert len(at.session_state["report"].ranked) == 5 and not at.warning
    assert any("Приоритет" in str(m.label) for m in at.metric)

    # новые объекты не попадают в результаты без пересчёта
    open_page(at, "Ввод месторождений")
    at.button(key="add_example").click().run()
    open_page(at, "Результаты")
    assert "список месторождений" in texts(at.warning) and len(at.session_state["report"].ranked) == 5
    at.button(key="refresh_results").click().run()
    assert len(at.session_state["report"].ranked) == 10 and not at.warning

    # веса применяются только кнопкой «Обновить результаты»; сброс возвращает значения по умолчанию
    open_page(at, "Ввод месторождений")
    at.slider(key="w_kh").set_value(55).run()
    at.button(key="reset_weights_input").click().run()  # кнопка над ползунками
    assert at.session_state["weights"]["kh"] == 30 and at.slider(key="w_kh").value == 30
    at.slider(key="w_kh").set_value(80).run()
    open_page(at, "Результаты")
    assert "веса факторов" in texts(at.warning) and at.session_state["report"].weights["kh"] == 30
    at.button(key="reset_weights").click().run()
    assert at.session_state["weights"]["kh"] == 30 and not at.warning

    # вид для телефона, выбор объекта, выгрузка в CSV
    at.radio(key="view").set_value("Телефон").run()
    assert not at.exception
    at.session_state["works_object"] = 9
    at.radio(key="export_fmt").set_value("CSV").run()
    assert not at.exception

    # удаление и очистка списка
    open_page(at, "Ввод месторождений")
    at.multiselect(key="to_delete").set_value(["Объект 338", "Объект 355"])
    at.button(key="delete").click().run()
    assert len(at.session_state["fields"]) == 8
    at.button(key="clear_list").click().run()
    assert at.session_state["fields"] == []


def test_stale_modules_after_update():
    """Streamlit Cloud после обновления из GitHub может оставить в памяти прежние модули msb
    и прежний расчёт в сессии: приложение должно выгрузить их, а не падать."""
    import sys
    import types

    at = start()
    open_page(at, "Ввод месторождений")
    at.button(key="add_example").click().run()
    at.button(key="refresh").click().run()
    assert at.session_state["page"] == "Результаты"

    # прежняя версия: в словарях нет групп стадий, расчёт в сессии сделан старым кодом
    sys.modules["msb"].CODE_VERSION = "old"
    sys.modules["msb.dictionaries"] = types.ModuleType("msb.dictionaries")
    at.session_state["report_code"] = "old"
    at.run()
    assert not at.exception
    assert at.session_state["report"] is None and "Приложение обновлено" in texts(at.info)

    at.button(key="refresh_results").click().run()
    assert not at.exception and len(at.session_state["report"].ranked) == 5
    at.session_state["works_object"] = 0
    at.run()
    assert not at.exception
