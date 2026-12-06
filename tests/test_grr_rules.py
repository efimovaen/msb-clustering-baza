"""Подбор ГРР: примеры, проверка файла правил и проверка на тестовой выборке.

На тестовой выборке проверяется, что
  - у каждой предложенной работы есть обоснование, ссылок на пункты нормативных документов в текстах нет;
  - мероприятий по освоению и контролю разработки (ГРП, МУН, кислотные обработки, боковые стволы) нет;
  - скважинные исследования (керн, ГИС, ГДИС, ГКИ, испытание, пробы) предлагаются только в новых скважинах;
  - работы соответствуют стадии разработки, решению рейтинга и типу флюида;
  - резерву и невыгодным объектам не предлагается бурение новых скважин.
Условия правил используют только сведения из данных и результатов модели (стадия, решение рейтинга, флюид,
кластер, уверенность отнесения); признаков, которых в данных нет, в условиях быть не должно.
"""

import re

import pandas as pd
import pytest

from msb import report
from msb.ranking import DEFAULT_WEIGHTS, LOW, NOT_RATED, PRIORITY, RESERVE
from msb.works import CHECK, CONFIDENT, DECISION, IF_RETURNED, INDIRECT, WORKS, check_rules, load_rules, propose

from .conftest import ROOT

RULES = load_rules()
BY_CODE = {r["code"]: r for r in RULES["rules"]}
NEW_WELLS = {code for code, r in BY_CODE.items() if r.get("new_wells")}
STAGE_OF = {"Р": {"exploration", "unknown"}, "В": {"commissioning"}, "Э": {"production", "shut_in"}, "З": {"final"}}
NOT_GRR = re.compile(r"ГРП|гидроразрыв|кислотн|МУН|увеличения отдачи|боков|ГТМ|геолого-технич|сайклинг|инфраструктур",
                     re.IGNORECASE)
NPA = re.compile(r"\bп\. ?\d|приказ|распоряжени|Правила разработки|Классификаци|№")
WELL_STUDY = re.compile(r"керн|ГИС|ГДИС|ГКИ|испытани|проб газа|глубинных проб|газодинамическ|газоконденсатные исследования")
FLUID_MARK = {"OIL": "PVT-исследования нефти", "GAS": "газодинамические исследования",
              "GAS-CONDENSATE": "газоконденсатные исследования"}


def codes(items):
    return [w["Источник"].split()[-1] for w in items if w["Источник"].startswith("правило")]


@pytest.fixture(scope="module")
def examples(model):
    fields = pd.read_csv(ROOT / "data" / "candidates_example.csv", index_col="row_id")
    abandoned = pd.read_csv(ROOT / "data" / "train.csv", index_col="row_id").loc[[85]].assign(Object="Объект 85")
    return report.build(model, pd.concat([fields, abandoned]), DEFAULT_WEIGHTS, RULES)


@pytest.fixture(scope="module")
def test_report(model):
    fields = pd.read_csv(ROOT / "data" / "test.csv", index_col="row_id")
    if "Object" not in fields:
        fields["Object"] = [f"Объект {i}" for i in fields.index]
    return report.build(model, fields, DEFAULT_WEIGHTS, RULES)


def test_rules_file_is_valid():
    assert check_rules(RULES) == []
    assert len({r["code"] for r in RULES["rules"]}) == len(RULES["rules"])
    # бурение новых скважин предлагается только при решении «Приоритет»
    assert all(r["verdict"] == ["priority"] for r in RULES["rules"] if r.get("new_wells"))


def test_rules_use_only_known_conditions():
    """Условие, которого нет в данных (например, сложное строение), файл правил не пропускает."""
    broken = {**RULES, "rules": [{**RULES["rules"][0], "complex": True}]}
    assert check_rules(broken) == ["Р1: неизвестные условия complex"]


def test_examples(examples):
    w = examples.works
    assert codes(w[355]) == ["Р1", "Р3", "Р4", "Р5"]  # разведка, газ, приоритет
    assert codes(w[400]) == ["Р2"]  # разведка, резерв: только переинтерпретация имеющихся данных
    assert codes(w[338]) == ["В1", "В2", "В3"]  # в разбуривании, приоритет
    for i in [362, 382]:  # продолжение разбуривания, невыгоден: работы резерва на случай возврата в план
        assert w[i][0]["Работа"].startswith("Не включать")
        assert codes(w[i]) == ["В4"] and w[i][-1]["Блок"] == IF_RETURNED
    assert examples.ranked.loc[85, "Verdict"] == NOT_RATED
    assert [x["Работа"] for x in w[85]] == ["ГРР не планируются"]
    # тип флюида меняет исследования в новых скважинах и порядок пробной эксплуатации
    text = {x["Источник"]: x["Работа"] for x in w[355]}
    assert "газодинамические исследования" in text["правило Р3"] and "по решению недропользователя" in text["правило Р4"]
    assert "PVT-исследования нефти" in {x["Источник"]: x["Работа"] for x in w[338]}["правило В2"]


def test_fluid_studies_only_with_new_wells(model):
    """Исследования флюида выдаются только вместе с бурением новых скважин (газоконденсатный объект 362)."""
    fields = pd.read_csv(ROOT / "data" / "candidates_example.csv", index_col="row_id")
    row = model.predict(fields).loc[362]
    for verdict in [RESERVE, LOW]:  # без бурения новых скважин исследований нет
        texts = " ".join(x["Работа"] for x in propose(fields.loc[362], row, RULES, verdict))
        assert not WELL_STUDY.search(texts)
    items = propose(fields.loc[362], row, RULES, PRIORITY)  # приоритет: доразведка с новыми скважинами
    text = {x["Источник"]: x["Работа"] for x in items}
    assert "газоконденсатные исследования" in text["правило В2"] and not WELL_STUDY.search(text["правило В3"])


def check_object(row, items):
    """Все проверки корректности перечня ГРР для одного объекта; возвращает список нарушений."""
    errors = []
    if row["Group"] != "Model":
        return [] if len(items) == 1 and items[0]["Блок"] == DECISION else ["нет строки о данных"]
    if row["Stage group"] == "retired":
        return [] if [x["Работа"] for x in items] == ["ГРР не планируются"] and row["Verdict"] == NOT_RATED \
            else ["выбывшая залежь получила работы или решение"]
    if not items:
        errors.append("пустой перечень")
    for w in items:
        text = w["Работа"]
        if NOT_GRR.search(text):
            errors.append(f"не ГРР: {text}")
        if w["Блок"] == DECISION:
            continue
        if not w["Источник"].startswith("правило"):  # «ГРР не требуются» в блоке возврата в план
            if row["Verdict"] != LOW or w["Работа"] != "ГРР не требуются":
                errors.append(f"лишняя строка: {text}")
            continue
        code = w["Источник"].split()[-1]
        rule = BY_CODE[code]
        if not w["Обоснование"] or NPA.search(text + " " + w["Обоснование"]):
            errors.append(f"{code}: нет обоснования или есть ссылка на документ")
        if WELL_STUDY.search(text) and code not in NEW_WELLS:
            errors.append(f"{code}: скважинные исследования без новых скважин")
        if code in NEW_WELLS and FLUID_MARK[row["Fluid"]] not in text:
            errors.append(f"{code}: исследования не соответствуют флюиду {row['Fluid']}")
        if code[0] in STAGE_OF and row["Stage group"] not in STAGE_OF[code[0]]:
            errors.append(f"{code}: не та стадия ({row['Stage group']})")
        allowed = {PRIORITY} if rule.get("verdict") == ["priority"] else \
            {RESERVE, LOW} if rule.get("verdict") == ["reserve"] else {PRIORITY, RESERVE, LOW}
        if row["Verdict"] not in allowed:
            errors.append(f"{code}: не то решение ({row['Verdict']})")
        if (w["Блок"] == IF_RETURNED) != (row["Verdict"] == LOW) or w["Блок"] not in (WORKS, IF_RETURNED):
            errors.append(f"{code}: не тот блок")
        if rule.get("new_wells") and row["Verdict"] != PRIORITY:
            errors.append(f"{code}: бурение новых скважин не при решении «Приоритет»")
        indirect = bool(INDIRECT & set(rule)) or row["Stage group"] == "unknown"
        if w["Надёжность"] != (CHECK if indirect else CONFIDENT):
            errors.append(f"{code}: неверная надёжность")
    if row["Verdict"] == LOW and not items[0]["Работа"].startswith("Не включать") \
            and not items[1]["Работа"].startswith("Не включать"):
        errors.append("невыгодный объект без строки «Не включать в план»")
    return errors


def test_test_sample(test_report):
    """Все 133 объекта тестовой выборки: перечень ГРР корректен по всем проверкам."""
    rep = test_report
    assert len(rep.works) == 133
    problems = {i: check_object(rep.ranked.loc[i], rep.works[i]) for i in rep.ranked.index}
    problems = {i: p for i, p in problems.items() if p}
    assert problems == {}


def test_every_rule_is_used(model, test_report):
    """Каждое правило срабатывает хотя бы на одном объекте обучающей или тестовой выборки."""
    train = pd.read_csv(ROOT / "data" / "train.csv", index_col="row_id")
    if "Object" not in train:
        train["Object"] = [f"Объект {i}" for i in train.index]
    rep = report.build(model, train, DEFAULT_WEIGHTS, RULES)
    used = {c for items in list(rep.works.values()) + list(test_report.works.values()) for c in codes(items)}
    assert used == set(BY_CODE)
