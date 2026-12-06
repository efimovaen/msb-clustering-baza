"""Расчёт результатов для списка объектов: рейтинг, работы ГРР, сводка и таблицы выгрузки.

Результат вычисляется один раз (по кнопке «Обновить результаты») и хранится в сессии приложения,
поэтому переключение вида, выбор объекта и выгрузка не повторяют расчёт.
"""

from dataclasses import dataclass, field

import pandas as pd

from .ranking import rank
from .works import CHECK, CONFIDENT, DECISION, propose


@dataclass
class Report:
    fields: pd.DataFrame  # входные объекты: Object и исходные признаки
    ranked: pd.DataFrame  # результат rank(): кластер, балл, вклад факторов, решение, место
    works: dict  # индекс объекта -> список работ ГРР
    summary: pd.DataFrame  # строка на объект: место, решение, балл, число работ по надёжности
    export: pd.DataFrame  # строка на работу: для выгрузки
    weights: dict  # веса факторов, по которым посчитан рейтинг
    version: int = 0  # номер состояния списка объектов на момент расчёта
    cache: dict = field(default_factory=dict)  # графики и файлы выгрузки, построенные при показе


def place(rank_value):
    return "" if pd.isna(rank_value) else str(int(rank_value))


def build(model, fields, weights, rules, version=0):
    pred = model.predict(fields)
    ranked = rank(model, pred, weights)
    raw_rows = fields.to_dict("index")  # словари вместо строк pandas: подбор работ быстрее в разы
    rows = ranked.to_dict("index")

    works, summary, export = {}, [], []
    for idx in ranked.index:
        row = rows[idx]
        name = raw_rows[idx]["Object"]
        verdict = row["Verdict"] if row["Group"] == "Model" else None
        items = propose(raw_rows[idx], row, rules, verdict)
        works[idx] = items
        decision = [w for w in items if w["Блок"] == DECISION]
        rest = [w for w in items if w["Блок"] != DECISION]
        score = round(row["Score"], 1) if pd.notna(row["Score"]) else None
        summary.append({
            "Место": place(row["Rank"]), "Объект": name, "Решение": row["Verdict"], "Балл": score,
            "Уверенные": sum(w["Надёжность"] == CONFIDENT for w in rest),
            "Требуют проверки": sum(w["Надёжность"] == CHECK for w in rest),
            "Главное": (decision or rest or [{"Работа": "—"}])[0]["Работа"],
            "Основание": row["Reasons"],
        })
        for w in items:
            export.append({
                "Место": place(row["Rank"]), "Объект": name, "Решение": row["Verdict"], "Балл": score,
                "Кластер": row["Cluster"], "Уверенность отнесения": row["Confidence"],
                "Статус залежи": raw_rows[idx]["Reservoir status"], "Блок": w["Блок"],
                "Надёжность": w["Надёжность"], "Вид ГРР": w["Вид ГРР"], "Работа": w["Работа"],
                "Обоснование": w["Обоснование"], "Нормативный документ": w["Основание"], "Правило": w["Источник"],
            })
    return Report(fields, ranked, works, pd.DataFrame(summary, index=ranked.index), pd.DataFrame(export),
                  dict(weights), version)
