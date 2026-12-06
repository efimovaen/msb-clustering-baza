"""Ранжирование кандидатов на разработку.

Экономических показателей в данных нет, поэтому балл приоритета представляет собой гипотезу,
основанную на геолого-промысловых признаках. Используются пять факторов, каждый из которых
переводится в процентиль относительно объектов обучающей выборки (0–100):
  cluster     - приоритет кластера объекта (средний процентиль kh и φh объектов кластера);
  kh          - проводимость, проницаемость × эфф. толщина: от неё зависит дебит;
  phih        - ёмкость, пористость × эфф. толщина: запасы на единицу площади;
  depth       - глубина: чем глубже, тем дороже скважина и тем ниже балл;
  confidence  - насколько уверенно объект отнесён к своему кластеру.
Балл равен взвешенному среднему процентилей; по баллу объекту присваивается решение.
Выработанные и ликвидированные залежи получают решение «Не оценивается».
"""

import numpy as np
import pandas as pd

from . import dictionaries as dic

FACTORS = {
    "cluster": "Приоритет кластера",
    "kh": "Продуктивность kh",
    "phih": "Запасы на площадь φh",
    "depth": "Глубина залегания",
    "confidence": "Уверенность отнесения",
}
DEFAULT_WEIGHTS = {"cluster": 25, "kh": 30, "phih": 20, "depth": 15, "confidence": 10}

# решения и пороги
PRIORITY = "Приоритет"
RESERVE = "Резерв"
LOW = "Не выгоден на текущих данных"
NOT_RATED = "Не оценивается"
PRIORITY_MIN = 60  # балл 60 и выше - приоритет
RESERVE_MIN = 40  # 40–60 - резерв, ниже - не выгоден
KH_FLOOR = 10  # kh в нижних 10 % выборки - не выгоден при любом балле
RETIRED_REASON = "залежь выработана или ликвидирована, ГРР не планируются"

# как объяснять фактор пользователю: (если он поднял балл, если опустил)
PHRASES = {
    "cluster": ("тип {cluster} с высоким приоритетом", "тип {cluster} с низким приоритетом"),
    "kh": ("kh выше, чем у {pct}% объектов", "kh ниже, чем у {inv}% объектов"),
    "phih": ("φh выше, чем у {pct}% объектов", "φh ниже, чем у {inv}% объектов"),
    "depth": ("неглубокий: мельче {pct}% объектов", "глубокий: глубже {inv}% объектов"),
    "confidence": ("уверенно относится к {cluster}", "уверенность отнесения ниже, чем у {inv}% объектов"),
}


def factor_scores(model, pred):
    """Процентили факторов для объектов группы Model."""
    m = pred[pred["Group"] == "Model"]
    return pd.DataFrame(
        {
            "cluster": m["Cluster"].map(model.params["cluster_priority"]),
            "kh": model.percentile("kh", m["kh"]),
            "phih": model.percentile("phih", m["phih"]),
            "depth": 100 - model.percentile("Depth", m["Depth"]),  # глубже - хуже
            "confidence": model.margin_percentile(m["margin"]),
        },
        index=m.index,
    )


def explain(scores, weights, cluster):
    """Короткое объяснение: два самых сильных довода за и один против.

    Сила довода - насколько фактор отличается от середины (50) с учётом его веса.
    """
    impact = {f: (scores[f] - 50) * weights[f] for f in FACTORS}
    pros = sorted([f for f in FACTORS if impact[f] > 0], key=lambda f: -impact[f])[:2]
    cons = sorted([f for f in FACTORS if impact[f] < 0], key=lambda f: impact[f])[:1]

    parts = []
    for f in pros:
        pct = int(round(scores[f]))
        parts.append("+ " + PHRASES[f][0].format(pct=pct, inv=100 - pct, cluster=cluster))
    for f in cons:
        pct = int(round(scores[f]))
        parts.append("− " + PHRASES[f][1].format(pct=pct, inv=100 - pct, cluster=cluster))
    return "; ".join(parts)


def decide(score, kh_score):
    if kh_score < KH_FLOOR:
        return LOW
    if score >= PRIORITY_MIN:
        return PRIORITY
    if score >= RESERVE_MIN:
        return RESERVE
    return LOW


def rank(model, pred, weights=None):
    """Балл, вклад каждого фактора, решение и объяснение. Сначала приоритет, в конце - не оцениваемые."""
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    total = sum(weights[f] for f in FACTORS)
    if total <= 0:
        raise ValueError("Сумма весов должна быть больше нуля")
    w = {f: weights[f] / total for f in FACTORS}  # веса в сумме дают 1

    out = pred.copy()
    scores = factor_scores(model, pred)
    for f in FACTORS:
        out[f"score_{f}"] = scores[f]
        out[f"contrib_{f}"] = scores[f] * w[f]  # сколько баллов дал фактор
    out["Score"] = sum(out[f"contrib_{f}"] for f in FACTORS)

    # выбывшие залежи (выработанные и ликвидированные) не ранжируются: по Правилам разработки
    # (п. 4.10) после завершения разработки выполняются ликвидационные работы, ГРР не планируются
    retired = (out["Group"] == "Model") & (out["Stage group"] == "retired")
    for col in ["Score"] + [f"contrib_{f}" for f in FACTORS]:
        out.loc[retired, col] = np.nan

    verdicts, reasons = [], []
    for idx, row in out.iterrows():
        if row["Group"] != "Model":
            verdicts.append(NOT_RATED)
            reasons.append(row["Reason"])
            continue
        if retired[idx]:
            verdicts.append(NOT_RATED)
            reasons.append(f"{RETIRED_REASON} (статус залежи «{dic.STATUS_RU.get(row['Status'], row['Status'])}»)")
            continue
        verdict = decide(row["Score"], row["score_kh"])
        text = explain(scores.loc[idx], w, row["Cluster"])
        if row["score_kh"] < KH_FLOOR:
            text = "kh в нижних 10% выборки, ожидаемый дебит очень низкий; " + text
        verdicts.append(verdict)
        reasons.append(text)
    out["Verdict"] = verdicts
    out["Reasons"] = reasons

    # порядок: приоритет, резерв, не выгоден, не оценивается; внутри - по баллу
    order = {PRIORITY: 0, RESERVE: 1, LOW: 2, NOT_RATED: 3}
    out["_order"] = out["Verdict"].map(order)
    out = out.sort_values(["_order", "Score"], ascending=[True, False]).drop(columns="_order")

    rated = out["Verdict"] != NOT_RATED
    out["Rank"] = np.nan
    out.loc[rated, "Rank"] = np.arange(1, rated.sum() + 1)
    return out
