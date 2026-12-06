"""Чтение и запись таблиц, список объектов и расчёт результатов без интерфейса."""

import pandas as pd
import pytest

from msb import dictionaries as dic
from msb import report, tables
from msb.ranking import DEFAULT_WEIGHTS
from msb.works import CHECK, CONFIDENT, load_rules

from .conftest import ROOT


@pytest.fixture(scope="module")
def example():
    return pd.read_csv(ROOT / "data" / "candidates_example.csv").drop(columns="row_id")


def test_csv_from_excel_with_semicolon_comma_and_cp1251(example):
    text = example.to_csv(sep=";", index=False, decimal=",")
    df = tables.read_table("list.csv", text.encode("cp1251"))
    assert tables.missing_columns(df) == []
    assert df["Porosity"].tolist() == example["Porosity"].tolist()
    assert df["Object"].tolist() == example["Object"].tolist()


def test_xlsx_round_trip(example):
    data, name, mime = tables.to_file({"Месторождения": example, "Признаки": tables.feature_table()}, "XLSX", "t")
    assert name == "t.xlsx" and mime == tables.XLSX_MIME
    back = tables.read_table(name, data)
    pd.testing.assert_frame_equal(back, example, check_dtype=False)


def test_missing_columns_are_reported(example):
    assert tables.missing_columns(example.drop(columns=["Porosity", "Lithology"])) == ["Lithology", "Porosity"]


def test_records_get_unique_names_and_normalized_values(example):
    df = example.head(2).copy()
    df["Object"] = ["Объект 338", None]
    df.loc[0, "Lithology"] = "  sandstone "
    recs = tables.to_records(df, taken={"Объект 338"})
    assert [r["Object"] for r in recs] == ["Объект 338 (2)", "Месторождение 3"]  # номер = позиция в списке
    assert recs[0]["Lithology"] == "SANDSTONE"
    assert set(recs[0]) == set(tables.COLUMNS)


def test_feature_table_and_known_values():
    ft = tables.feature_table()
    assert ft.columns.tolist() == ["№", "Признак", "Тип"]
    assert ft["№"].tolist() == list(range(1, 12))
    assert ft["Тип"].tolist() == ["категориальный"] * 6 + ["числовой"] * 5
    case = pd.concat([pd.read_csv(ROOT / "data" / f) for f in ["train.csv", "test.csv"]])
    values = tables.known_values(case)
    assert set(values) == set(dic.RAW_CATEGORICAL) and "SANDSTONE" in values["Lithology"]


def test_report(model, example):
    rep = report.build(model, example, DEFAULT_WEIGHTS, load_rules(), version=3)
    assert rep.summary["Объект"].tolist() == ["Объект 338", "Объект 355", "Объект 400", "Объект 382", "Объект 362"]
    assert rep.summary["Место"].tolist() == ["1", "2", "3", "4", "5"]
    assert len(rep.export) == sum(len(w) for w in rep.works.values())
    # в примере нет объектов вблизи границы кластеров и объектов на стадии эксплуатации: все работы уверенные
    assert set(rep.export["Надёжность"]) == {CONFIDENT} and CHECK not in set(rep.export["Надёжность"])
    assert rep.version == 3 and rep.weights == DEFAULT_WEIGHTS and rep.cache == {}
    assert report.build(model, example, DEFAULT_WEIGHTS, load_rules()).cache is not rep.cache


def test_new_values_detects_typos_but_not_new_order():
    case = pd.concat([pd.read_csv(ROOT / "data" / f) for f in ["train.csv", "test.csv"]])
    known = tables.known_values(case)
    rec = {c: known[c][0] for c in dic.RAW_CATEGORICAL}
    assert tables.new_values(rec, known) == []
    rec["Tectonic regime"] = "EXTENSION/COMPRESSION/SALTX"  # известные составляющие в другом порядке и одна новая
    rec["Lithology"] = "SANDSTON"
    assert tables.new_values(rec, known) == [("Tectonic regime", "SALTX"), ("Lithology", "SANDSTON")]
