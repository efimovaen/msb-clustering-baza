"""Подбор геологоразведочных работ (ГРР).

Перечень ГРР для объекта зависит от трёх признаков:
1. группы стадии разработки (по статусу залежи): разведка, ввод в разработку, эксплуатация, завершающая стадия;
2. решения рейтинга: приоритет или резерв (невыгодному объекту работы подбираются как резерву
   и показываются в блоке «если объект вернут в план»);
3. типа флюида: он уточняет исследования в новых скважинах и порядок пробной эксплуатации.
Дополнительные условия - сложное строение, низкая уверенность отнесения к кластеру и кластер.
Правила, тексты и ссылки на нормативные документы хранятся в config/works.yaml.
Контроль разработки, ГТМ и мероприятия по освоению в перечень не входят.
"""

from pathlib import Path

import pandas as pd
import yaml

from . import dictionaries as dic
from .ranking import LOW, NOT_RATED, PRIORITY, RESERVE

RULES_FILE = Path(__file__).resolve().parent.parent / "config" / "works.yaml"

# Надёжность работы. Уверенная - условие правила опирается только на стадию, решение рейтинга и флюид.
# Требует проверки - правило использует косвенный признак (сложное строение, близость к границе
# кластеров, кластер) или стадия объекта неизвестна.
CONFIDENT = "уверенная"
CHECK = "требует проверки"
INDIRECT = {"complex", "low_confidence", "complex_or_low_confidence", "cluster"}

DECISION = "решение"
WORKS = "работы"
IF_RETURNED = "если объект вернут в план"
VERDICT_KEY = {PRIORITY: "priority", RESERVE: "reserve", LOW: "reserve"}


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


def complex_structure(raw_row, pred_row, rules):
    """Признак сложного строения и его описание для обоснования (пустая строка, если строение не сложное)."""
    spec = rules["complex_structure"]
    reasons = []
    found = sorted(object_tokens(raw_row) & set(spec["any_token"]))
    if found:
        reasons.append("в описании строения есть " + ", ".join(found))
    if float(pred_row["NTG"]) < spec["ntg_below"]:
        reasons.append(f"доля коллектора {number(100 * float(pred_row['NTG']))} %, меньше {number(100 * spec['ntg_below'])} %")
    return "; ".join(reasons)


def document(basis, rules):
    """Ссылка на документ: короткий ключ из works.yaml заменяется полным названием."""
    for key, title in rules["documents"].items():
        basis = basis.replace(f"{key},", f"{title},")
    return basis


def rule_applies(rule, facts):
    """Выполнены ли все условия правила (описание условий - в начале config/works.yaml)."""
    for key in ["stage", "status", "verdict", "cluster"]:
        if key in rule and facts[key] not in rule[key]:
            return False
    if "complex" in rule and rule["complex"] != facts["complex"]:
        return False
    if rule.get("low_confidence") and not facts["low_confidence"]:
        return False
    if rule.get("complex_or_low_confidence") and not (facts["complex"] or facts["low_confidence"]):
        return False
    return True


def work_text(rule, facts, rules):
    """Название работы с исследованиями в новых скважинах и порядком пробной эксплуатации."""
    text = rule["work"]
    if rule.get("new_wells"):
        studies = [rules["new_wells_base"], rules["fluid_studies"][facts["fluid"]]]
        if facts["cluster"] in rules.get("cluster_additions", {}):
            studies.append(rules["cluster_additions"][facts["cluster"]])
        text += ": " + "; ".join(studies)
    if rule.get("pilot"):
        text += " " + rules["pilot_by_fluid"][facts["fluid"]]
    return text


def item(work, why, source, block, reliability, basis="", grr_type=""):
    return {"Работа": work, "Обоснование": why, "Основание": basis, "Вид ГРР": grr_type, "Источник": source,
            "Блок": block, "Надёжность": reliability}


def propose(raw_row, pred_row, rules=None, verdict=None):
    """Перечень ГРР для одного объекта.

    Каждая работа - словарь с полями «Работа», «Обоснование», «Основание» (пункт нормативного документа),
    «Вид ГРР», «Источник» (код правила), «Блок» и «Надёжность».
    Блок «решение» - главный вывод по объекту, «работы» - ГРР, «если объект вернут в план» - ГРР
    для объекта, который сейчас невыгоден.
    """
    rules = rules or load_rules()
    raw_row, pred_row = dict(raw_row), dict(pred_row)  # из словаря значения читаются быстрее, чем из строки pandas

    # кластера нет: объясняем, что делать с данными
    if pred_row["Group"] != "Model":
        work = "Проверить и исправить исходные данные" if pred_row["Group"] == "Invalid data" \
            else "Оценивать отдельно, вне модели кейса"
        return [item(work, pred_row["Reason"], "проверка данных", DECISION, CONFIDENT)]

    status = dic.STATUS_RU.get(pred_row["Status"], pred_row["Status"])
    group = pred_row["Stage group"]
    out = []

    if group == "retired":
        spec = rules["retired"]
        return [item(spec["work"], spec["why"].format(status=status), "стадия разработки", DECISION, CONFIDENT,
                     document(spec["basis"], rules))]

    if pred_row["Warnings"]:
        out.append(item("Уточнить исходные данные", "; ".join(pred_row["Warnings"]) + ".", "проверка данных",
                        DECISION, CONFIDENT))
    if verdict == LOW:
        out.append(item("Не включать в ближайший план ГРР, собрать данные для переоценки",
                        "По имеющимся признакам объект заметно уступает другим кандидатам.", "ранжирование",
                        DECISION, CONFIDENT))

    stage = group
    if group in rules["stage_as"]:
        spec = rules["stage_as"][group]
        stage = spec["as"]
        out.append(item(spec["work"], spec["why"].format(status=status), "стадия разработки", DECISION, CONFIDENT))

    complex_reason = complex_structure(raw_row, pred_row, rules)
    margin = pred_row["margin"]
    facts = {
        "stage": stage,
        "status": pred_row["Status"],
        "verdict": VERDICT_KEY.get(verdict),
        "cluster": pred_row["Cluster"],
        "fluid": pred_row["Fluid"],
        "complex": bool(complex_reason),
        "low_confidence": pred_row["Confidence"] == "низкая",
    }
    if not complex_reason and facts["low_confidence"]:
        complex_reason = "объект находится вблизи границы кластеров"
    values = {
        "status": status,
        "stage": dic.STAGE_GROUP_RU[stage],
        "verdict": RESERVE if verdict == LOW else verdict,  # невыгодному объекту работы подбираются как резерву
        "complex_reason": complex_reason,
        "margin": number(float(margin), 3) if pd.notna(margin) else "",
        "cluster": pred_row["Cluster"],
    }

    block = IF_RETURNED if verdict == LOW else WORKS
    found = []
    for rule in rules["rules"]:
        if not rule_applies(rule, facts):
            continue
        indirect = bool(INDIRECT & set(rule)) or group == "unknown"
        found.append(item(work_text(rule, facts, rules), rule["why"].format(**values),
                          f"правило {rule['code']}", block, CHECK if indirect else CONFIDENT,
                          document(rule["basis"], rules), rule["grr_type"]))
    if not found:
        # правила не предусматривают ГРР: для невыгодного объекта - на случай возврата в план
        spec = rules["no_works"]
        note = "" if facts["complex"] else ", без признаков сложного строения"
        found.append(item(spec["work"], spec["why"].format(complex_note=note, **values), "правила подбора ГРР",
                          IF_RETURNED if verdict == LOW else DECISION, CONFIDENT))
    return out + found


def check_rules(rules):
    """Проверка файла правил: каждая работа относится к виду ГРР из нормативного списка и ссылается на документ.

    Возвращает список ошибок (пустой, если ошибок нет)."""
    errors = []
    allowed_stages = {"exploration", "commissioning", "production", "final"}
    for rule in rules["rules"]:
        name = rule.get("code", rule.get("id"))
        if rule.get("grr_type") not in rules["grr_types"]:
            errors.append(f"{name}: вид работ «{rule.get('grr_type')}» не входит в список ГРР")
        if not rule.get("basis") or not rule.get("work") or not rule.get("why"):
            errors.append(f"{name}: нет текста работы, обоснования или ссылки на документ")
        if set(rule.get("stage", [])) - allowed_stages:
            errors.append(f"{name}: неизвестная группа стадии")
        if set(rule.get("verdict", [])) - {"priority", "reserve"}:
            errors.append(f"{name}: неизвестное решение рейтинга")
    return errors


__all__ = ["CHECK", "CONFIDENT", "DECISION", "IF_RETURNED", "WORKS", "NOT_RATED", "check_rules", "load_rules", "propose"]
