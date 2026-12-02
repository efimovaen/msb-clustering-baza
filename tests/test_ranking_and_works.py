"""Ранжирование пяти кандидатов из примера и подбор работ ГРР."""

import pandas as pd
import pytest

from msb.ranking import FACTORS, LOW, NOT_RATED, PRIORITY, rank
from msb.works import CHECK, CONFIDENT, load_rules, propose

from .conftest import ROOT


@pytest.fixture(scope="module")
def candidates():
    return pd.read_csv(ROOT / "data" / "candidates_example.csv", index_col="row_id")


def test_example_ranking(model, candidates):
    r = rank(model, model.predict(candidates))
    assert r.index.tolist() == [338, 355, 400, 382, 362]
    assert r["Verdict"].tolist()[:2] == [PRIORITY, PRIORITY]
    assert set(r["Verdict"].tolist()[3:]) == {LOW}
    assert r["Rank"].tolist() == [1, 2, 3, 4, 5]


def test_weights_change_the_order(model, candidates):
    only_kh = {f: 0 for f in FACTORS} | {"kh": 1}
    r = rank(model, model.predict(candidates), only_kh)
    assert r[r["Verdict"] != LOW]["kh"].is_monotonic_decreasing
    with pytest.raises(ValueError):
        rank(model, model.predict(candidates), {f: 0 for f in FACTORS})


def test_invalid_rows_go_last(model, candidates):
    rows = candidates.copy()
    rows.loc[338, "Porosity"] = 120
    r = rank(model, model.predict(rows))
    assert r.index[-1] == 338 and r.loc[338, "Verdict"] == NOT_RATED and pd.isna(r.loc[338, "Rank"])


def test_rules_file():
    rules = load_rules()
    assert set(rules["cluster_packages"]) == {"C1", "C2", "C3"}
    assert all(r.get("id") and r.get("work") and r.get("why") for r in rules["rules"])


def test_works_follow_features(model, candidates):
    r = rank(model, model.predict(candidates))
    works = {i: [w["Работа"] for w in propose(candidates.loc[i], r.loc[i], None, r.loc[i, "Verdict"])] for i in r.index}
    assert any("через соль" in w for w in works[400])  # в тектоническом режиме есть EVAPORITE
    assert any(w.startswith("Гидроразрыв") for w in works[362])  # песчаник, 5 мД
    assert any("Кислотные" in w for w in works[382])  # карбонаты, 0,8 мД
    assert works[382][0].startswith("Не включать")  # сейчас разрабатывать невыгодно
    assert any("газа" in w for w in works[355])  # газовый объект


def test_reliability_of_works(model, candidates):
    r = rank(model, model.predict(candidates))
    for i in r.index:
        for w in propose(candidates.loc[i], r.loc[i], None, r.loc[i, "Verdict"]):
            if w["Блок"] == "решение":
                continue
            # уверенная работа опирается на признаки объекта, работа только из пакета кластера требует проверки
            expected = CONFIDENT if "признаки объекта" in w["Источник"] else CHECK
            assert w["Надёжность"] == expected
