"""Подбор работ ГРР.

Перечень работ для объекта формируется из двух источников:
1. пакет работ кластера;
2. правила, срабатывающие по признакам объекта (низкая проницаемость, малая толщина, соль,
   глубина, газовый флюид, стадия разработки и др.).
Наборы и правила хранятся в config/works.yaml и изменяются без правки кода.
"""

from pathlib import Path

import pandas as pd
import yaml

from . import dictionaries as dic

RULES_FILE = Path(__file__).resolve().parent.parent / "config" / "works.yaml"
LOW = "Не выгоден на текущих данных"

# Надёжность рекомендации. Уверенная работа следует из измеренных параметров самого объекта
# (сработало правило по его признакам); работа, перенесённая только по аналогии с типовым
# пакетом работ кластера, требует проверки специалистом.
CONFIDENT = "уверенная"
CHECK = "требует проверки"


def load_rules(path=RULES_FILE):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def number(value, digits=0):
    """Число по-русски: пробел между разрядами, запятая перед дробной частью."""
    text = f"{value:,.{digits}f}".replace(",", " ")
    return text.replace(".", ",")


def object_tokens(raw_row):
    """Все компоненты тектонического режима и структурной обстановки объекта."""
    return set(dic.tokens(raw_row["Tectonic regime"])) | set(dic.tokens(raw_row["Structural setting"]))


def text_values(pred_row):
    """Значения, которые подставляются в тексты обоснований: {Depth}, {kh} и т. д."""
    perm = float(pred_row["Permeability"])
    perm_digits = 2 if perm < 1 else 1 if perm < 10 else 0
    margin = pred_row["margin"]
    return {
        "Depth": number(float(pred_row["Depth"])),
        "net_pay": number(float(pred_row["net_pay"])),
        "NTG_pct": number(100 * float(pred_row["NTG"])),
        "Porosity": number(float(pred_row["Porosity"]), 1),
        "Permeability": number(perm, perm_digits),
        "kh": number(float(pred_row["kh"])),
        "phih": number(float(pred_row["phih"]), 1),
        "stage": dic.STAGE_RU.get(pred_row["Stage"], pred_row["Stage"]),
        "margin": number(float(margin), 3) if pd.notna(margin) else "",
        "warnings": "; ".join(pred_row["Warnings"]),
        "cluster": pred_row["Cluster"],
        "tokens": "",  # заполняется для правил с any_token
    }


def rule_applies(rule, raw_row, pred_row, tokens=None):
    """Выполнены ли все условия правила (описание условий - в начале config/works.yaml).

    tokens - компоненты тектонического режима и структурной обстановки, если уже вычислены."""
    values = {col: pred_row[col] for col in ["Depth", "net_pay", "NTG", "Porosity", "Permeability", "kh", "phih"]}
    checks = {
        "cluster": pred_row["Cluster"],
        "lithology_group": pred_row["Lithology group"],
        "fluid": pred_row["Fluid"],
        "stage": pred_row["Stage"],
        "confidence": pred_row["Confidence"],
    }
    for key, actual in checks.items():
        if key in rule and actual not in rule[key]:
            return False
    if rule.get("has_warnings") and not pred_row["Warnings"]:
        return False
    for col, limit in rule.get("below", {}).items():
        if not values[col] < limit:
            return False
    for col, limit in rule.get("at_least", {}).items():
        if not values[col] >= limit:
            return False
    if "any_token" in rule and not (tokens if tokens is not None else object_tokens(raw_row)) & set(rule["any_token"]):
        return False
    return True


def propose(raw_row, pred_row, rules=None, verdict=None):
    """Список работ для одного объекта.

    Каждая работа - словарь с полями «Работа», «Обоснование», «Источник», «Блок» и «Надёжность».
    Блок «решение» - главный вывод по объекту, «работы» - что делать,
    «если объект вернут в план» - работы для объекта, который сейчас невыгоден.
    """
    rules = rules or load_rules()
    raw_row, pred_row = dict(raw_row), dict(pred_row)  # из словаря значения читаются быстрее, чем из строки pandas

    # кластера нет: объясняем, что делать с данными
    if pred_row["Group"] != "Model":
        work = "Проверить и исправить исходные данные" if pred_row["Group"] == "Invalid data" \
            else "Оценивать отдельно, вне модели кейса"
        return [{"Работа": work, "Обоснование": pred_row["Reason"], "Источник": "проверка данных", "Блок": "решение",
                 "Надёжность": CONFIDENT}]

    values = text_values(pred_row)
    block = "если объект вернут в план" if verdict == LOW else "работы"
    works = {}  # id работы -> работа; одинаковый id из пакета и из правила объединяется

    if verdict == LOW:
        works["postpone"] = {
            "Работа": "Не включать в ближайший план ГРР, собрать данные для переоценки",
            "Обоснование": "По имеющимся признакам объект заметно уступает другим кандидатам.",
            "Источник": "ранжирование",
            "Блок": "решение",
            "Надёжность": CONFIDENT,
        }

    for item in rules["cluster_packages"].get(pred_row["Cluster"], []):
        works[item["id"]] = {
            "Работа": item["work"],
            "Обоснование": item["why"].format(**values),
            "Источник": f"пакет работ кластера {pred_row['Cluster']}",
            "Блок": block,
            "Надёжность": CHECK,
        }

    tokens = object_tokens(raw_row)
    for rule in rules["rules"]:
        if not rule_applies(rule, raw_row, pred_row, tokens):
            continue
        if "any_token" in rule:
            values["tokens"] = ", ".join(sorted(tokens & set(rule["any_token"])))
        why = rule["why"].format(**values)
        if rule["id"] in works:
            # работа уже есть в пакете кластера: добавляем причину, относящуюся к этому объекту
            works[rule["id"]]["Обоснование"] += " Для этого объекта: " + why[0].lower() + why[1:]
            works[rule["id"]]["Источник"] += " + признаки объекта"
            works[rule["id"]]["Надёжность"] = CONFIDENT  # работа кластера подтверждена признаками объекта
        else:
            works[rule["id"]] = {"Работа": rule["work"], "Обоснование": why, "Источник": "признаки объекта", "Блок": block,
                                 "Надёжность": CONFIDENT}

    return list(works.values())
