"""Входные и выходные таблицы: чтение CSV и XLSX, шаблон, выгрузка результатов, список признаков.

Модуль не зависит от Streamlit, поэтому проверяется тестами отдельно от интерфейса.
"""

import io

import pandas as pd

from . import dictionaries as dic

# Признаки входной таблицы: описание, вид признака и подсказка с единицами измерения
FEATURES = {
    "Tectonic regime": ("Тектонический режим", "категориальный, несколько значений через «/»", "—"),
    "Hydrocarbon type": ("Тип углеводорода", "категориальный", "—"),
    "Reservoir status": ("Статус разработки пласта", "категориальный", "—"),
    "Structural setting": ("Тип структуры", "категориальный, несколько значений через «/»", "—"),
    "Reservoir period": ("Период", "категориальный", "—"),
    "Lithology": ("Литологический тип", "категориальный", "—"),
    "Depth": ("Глубина залегания", "числовой", "в футах"),
    "Thickness (gross average ft)": ("Общая мощность, футы", "числовой", "в футах"),
    "Thickness (net pay average ft)": ("Эффективная мощность, футы", "числовой", "в футах"),
    "Porosity": ("Пористость", "числовой", "в процентах"),
    "Permeability": ("Проницаемость", "числовой", "в миллидарси"),
}
NAME_COLUMNS = ["Object", "Объект", "Name", "Название"]
COLUMNS = ["Object"] + dic.RAW_COLUMNS  # столбцы списка объектов в приложении
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def num(x, digits=None):
    """Число в русской записи: пробел между разрядами, запятая перед дробной частью."""
    if x is None or pd.isna(x):
        return "—"
    if digits is None:
        digits = 2 if abs(x) < 1 else 1 if abs(x) < 10 else 0
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def read_table(name, raw):
    """Таблица объектов из файла: XLSX или CSV (разделитель «,» или «;», UTF-8 или Windows-1251,
    десятичная точка или запятая)."""
    if name.lower().endswith(".xlsx"):
        df = pd.read_excel(io.BytesIO(raw))
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1251")
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    for c in dic.RAW_NUMERIC:
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(" ", "").str.replace(",", "."), errors="coerce")
    return df


def missing_columns(df):
    return [c for c in dic.RAW_COLUMNS if c not in df.columns]


def to_records(df, taken):
    """Строки таблицы в виде записей списка объектов. Пустые и повторяющиеся названия заменяются
    уникальными; taken - названия, которые уже есть в списке."""
    name_col = next((c for c in NAME_COLUMNS if c in df.columns), None)
    taken, records = set(taken), []
    for _, row in df.iterrows():
        name = "" if name_col is None or pd.isna(row[name_col]) else str(row[name_col])
        rec = {"Object": unique_name(name, taken)}
        taken.add(rec["Object"])
        for c in dic.RAW_CATEGORICAL:
            rec[c] = dic.norm(row.get(c))
        for c in dic.RAW_NUMERIC:
            rec[c] = float(pd.to_numeric(row.get(c), errors="coerce"))
        records.append(rec)
    return records


def unique_name(name, taken):
    base = " ".join(str(name).split()) or f"Месторождение {len(taken) + 1}"
    candidate, i = base, 2
    while candidate in taken:
        candidate, i = f"{base} ({i})", i + 1
    return candidate


def to_file(sheets, fmt, stem):
    """Файл для скачивания: CSV (первая таблица) или XLSX (каждая таблица на своём листе)."""
    if fmt == "CSV":
        first = next(iter(sheets.values()))
        return first.to_csv(index=False).encode("utf-8-sig"), f"{stem}.csv", "text/csv"
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for sheet, frame in sheets.items():
            frame.to_excel(xw, sheet_name=sheet, index=False)
    return buf.getvalue(), f"{stem}.xlsx", XLSX_MIME


def feature_table():
    """Признаки входной таблицы: номер, название столбца и тип (категориальный или числовой)."""
    names = dic.RAW_CATEGORICAL + dic.RAW_NUMERIC
    return pd.DataFrame({"№": range(1, len(names) + 1), "Признак": names,
                         "Тип": ["категориальный" if c in dic.RAW_CATEGORICAL else "числовой" for c in names]})


def new_values(record, known):
    """Категориальные значения объекта, которых нет среди известных. Для признаков с несколькими значениями
    через «/» проверяется каждая составляющая, поэтому новый порядок известных значений не считается новым."""
    found = []
    for c in dic.RAW_CATEGORICAL:
        value = record.get(c)
        if not value:
            continue
        if "несколько" in FEATURES[c][1]:
            seen = {t for v in known[c] for t in dic.tokens(v)}
            unknown = [t for t in dic.tokens(value) if t not in seen]
            if unknown:
                found.append((c, "/".join(sorted(unknown))))
        elif value not in known[c]:
            found.append((c, value))
    return found


def known_values(case):
    """Значения категориальных признаков из данных кейса: из них строятся подсказки при вводе."""
    return {c: sorted(case[c].dropna().map(dic.norm).unique()) for c in dic.RAW_CATEGORICAL}
