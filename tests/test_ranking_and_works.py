"""Ранжирование пяти кандидатов из примера и подбор работ ГРР."""

import pandas as pd
import pytest

from msb.ranking import FACTORS, LOW, NOT_RATED, PRIORITY, rank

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


def test_retired_fields_are_not_rated(model, candidates):
    """Выработанные и ликвидированные залежи не ранжируются; баллы остальных объектов не меняются."""
    rows = candidates.copy()
    rows.loc[400, "Reservoir status"] = "ABANDONED"
    rows.loc[355, "Reservoir status"] = "DEPLETED"
    before = rank(model, model.predict(candidates))
    after = rank(model, model.predict(rows))
    for i in [400, 355]:
        assert after.loc[i, "Verdict"] == NOT_RATED and pd.isna(after.loc[i, "Score"]) and pd.isna(after.loc[i, "Rank"])
        assert "ликвидирована" in after.loc[i, "Reasons"] or "выработана" in after.loc[i, "Reasons"]
    others = [338, 362, 382]
    assert after.loc[others, "Score"].round(6).tolist() == before.loc[others, "Score"].round(6).tolist()
    assert after.index[-2:].tolist() == [355, 400] or set(after.index[-2:]) == {355, 400}
