"""Модель приложения даёт те же кластеры, что исследовательский ноутбук."""

import pandas as pd
import pytest

from msb.model import ClusterModel

from .conftest import ROOT


@pytest.fixture(scope="module")
def data():
    train = pd.read_csv(ROOT / "data" / "train.csv", index_col="row_id")
    test = pd.read_csv(ROOT / "data" / "test.csv", index_col="row_id")
    return train, test


def test_medoids_are_the_notebook_ones(model):
    assert model.params["medoid_row_ids"] == [29, 11, 27]


@pytest.mark.parametrize("sample", ["train", "test"])
def test_labels_match_notebook(model, data, sample):
    raw = data[0] if sample == "train" else data[1]
    expected = pd.read_csv(ROOT / "tests" / f"notebook_{sample}_labels.csv", index_col=0)["Cluster"]
    got = model.predict(raw)["Cluster"]
    assert (got == expected.reindex(got.index)).all()


def test_saved_model_equals_refit(model, data):
    refit = ClusterModel.fit(data[0])
    assert refit.params["medoid_row_ids"] == model.params["medoid_row_ids"]
    assert refit.params["vocab"] == model.params["vocab"]
    for key in ["mean", "scale", "ranges"]:
        for c, v in refit.params[key].items():
            assert v == pytest.approx(model.params[key][c])


def test_unknown_values_are_processed_with_warnings(model, data):
    row = data[1].loc[[338]].copy()
    row["Reservoir period"] = "SOMETHING"
    row["Lithology"] = "OOLITIC GRAINSTONE"
    pred = model.predict(row).iloc[0]
    assert pred["Group"] == "Model"
    assert pred["Cluster"] in {"C1", "C2", "C3"}
    assert pd.notna(pred["d_C1"])
    assert len(pred["Warnings"]) == 2


def test_impossible_values_are_not_clustered(model, data):
    rows = data[1].loc[[338, 338]].copy()
    rows.index = [1, 2]
    rows.loc[1, "Thickness (net pay average ft)"] = rows.loc[1, "Thickness (gross average ft)"] + 1
    rows.loc[2, "Hydrocarbon type"] = "BITUMEN"
    pred = model.predict(rows)
    assert pred["Group"].tolist() == ["Invalid data", "Other"]
    assert pred["Cluster"].tolist() == ["Invalid data", "Other"]


def test_analogs(model, data):
    a = model.analogs(data[1].loc[338], n=5)
    assert len(a) == 5 and a["Расстояние"].is_monotonic_increasing
