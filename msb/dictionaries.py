"""Справочники, по которым исходные записи превращаются в признаки модели.

Правила те же, что в исследовательском ноутбуке (notebooks/clustering_research.ipynb).
"""

import numpy as np

# Числовые столбцы исходной таблицы (единицы как в данных кейса: футы, %, мД)
RAW_NUMERIC = [
    "Depth",
    "Thickness (gross average ft)",
    "Thickness (net pay average ft)",
    "Porosity",
    "Permeability",
]
# Категориальные столбцы исходной таблицы
RAW_CATEGORICAL = [
    "Tectonic regime",
    "Hydrocarbon type",
    "Reservoir status",
    "Structural setting",
    "Reservoir period",
    "Lithology",
]
# Все столбцы, которые должны быть во входном файле
RAW_COLUMNS = [
    "Tectonic regime",
    "Hydrocarbon type",
    "Reservoir status",
    "Structural setting",
    "Depth",
    "Reservoir period",
    "Lithology",
    "Thickness (gross average ft)",
    "Thickness (net pay average ft)",
    "Porosity",
    "Permeability",
]

# Флюиды, которые входят в область кейса; остальные (битум, газогидраты) получают группу Other
IN_SCOPE_FLUIDS = ["OIL", "GAS", "GAS-CONDENSATE"]

# Геологический период: базовые подразделения Международной стратиграфической шкалы.
# Для каждого: (начало, конец, эра), млн лет
GEO_UNITS = {
    "QUATERNARY": (2.58, 0.0, "Cenozoic"),
    "NEOGENE": (23.03, 2.58, "Cenozoic"),
    "PALEOGENE": (66.0, 23.03, "Cenozoic"),
    "CRETACEOUS": (145.0, 66.0, "Mesozoic"),
    "JURASSIC": (201.4, 145.0, "Mesozoic"),
    "TRIASSIC": (251.9, 201.4, "Mesozoic"),
    "PERMIAN": (298.9, 251.9, "Paleozoic"),
    "CARBONIFEROUS": (358.9, 298.9, "Paleozoic"),
    "DEVONIAN": (419.2, 358.9, "Paleozoic"),
    "SILURIAN": (443.8, 419.2, "Paleozoic"),
    "ORDOVICIAN": (485.4, 443.8, "Paleozoic"),
    "CAMBRIAN": (538.8, 485.4, "Paleozoic"),
    "PROTEROZOIC": (2500.0, 538.8, "Precambrian"),
    "ARCHEAN": (4031.0, 2500.0, "Precambrian"),
    "HADEAN": (4567.0, 4031.0, "Precambrian"),
}
UNIT_ORDER = list(GEO_UNITS)  # от самого молодого к самому древнему
# Записи более высокого ранга раскрываются в базовые подразделения
HIGHER_RANK = {
    "CENOZOIC": ["QUATERNARY", "NEOGENE", "PALEOGENE"],
    "MESOZOIC": ["CRETACEOUS", "JURASSIC", "TRIASSIC"],
    "PALEOZOIC": ["PERMIAN", "CARBONIFEROUS", "DEVONIAN", "SILURIAN", "ORDOVICIAN", "CAMBRIAN"],
    "PRECAMBRIAN": ["PROTEROZOIC", "ARCHEAN", "HADEAN"],
}

# Литология: основная порода - последнее слово записи (OOLITIC LIMESTONE -> LIMESTONE),
# каждая порода относится к одной генетической группе
ROCK_GROUP = {
    "CONGLOMERATE": "Clastic",
    "SANDSTONE": "Clastic",
    "SILTSTONE": "Clastic",
    "SHALE": "Clastic",
    "LIMESTONE": "Carbonate",
    "DOLOMITE": "Carbonate",
    "CHALK": "Carbonate",
    "CHERT": "Siliceous",
    "DIATOMITE": "Siliceous",
    "VOLCANICS": "Igneous/metamorphic",
    "BASEMENT": "Igneous/metamorphic",
}

# Исправление опечатки из данных и стадии разработки по статусу залежи
STATUS_FIX = {"SECOND PLATEAU PRODUTION": "SECOND PLATEAU PRODUCTION"}
STAGE = {
    "UNDEVELOPED": "Early",
    "DEVELOPING": "Early",
    "CONTINUING DEVELOPMENT": "Early",
    "PLATEAU PRODUCTION": "Plateau",
    "SECOND PLATEAU PRODUCTION": "Plateau",
    "MATURE PRODUCTION": "Mature",
    "DECLINING PRODUCTION": "Mature",
    "REJUVENATING": "Mature",
    "NEARLY DEPLETED": "Late",
    "DEPLETED": "Late",
    "ABANDONED": "Late",
    "TEMPORARILY SHUT-IN": "Shut-in",
    "UNKNOWN": "Unknown",
}

# Группа стадии для подбора ГРР. Соответствует степени освоения залежи по Классификации запасов
# (приказ Минприроды России № 477): разведка - запасы C1, C2; ввод в разработку - B1, B2 и частично A;
# эксплуатация и завершающая стадия - A; выбывшие залежи - ликвидационные работы (Правила разработки, п. 4.10).
STAGE_GROUP = {
    "UNDEVELOPED": "exploration",
    "DEVELOPING": "commissioning",
    "CONTINUING DEVELOPMENT": "commissioning",
    "PLATEAU PRODUCTION": "production",
    "SECOND PLATEAU PRODUCTION": "production",
    "MATURE PRODUCTION": "production",
    "DECLINING PRODUCTION": "production",
    "REJUVENATING": "production",
    "NEARLY DEPLETED": "final",
    "TEMPORARILY SHUT-IN": "shut_in",
    "DEPLETED": "retired",
    "ABANDONED": "retired",
    "UNKNOWN": "unknown",
}
STAGE_GROUP_RU = {
    "exploration": "разведка",
    "commissioning": "ввод в разработку",
    "production": "эксплуатация",
    "final": "завершающая стадия",
    "shut_in": "добыча остановлена",
    "retired": "залежь выбыла",
    "unknown": "стадия неизвестна",
}
STATUS_RU = {
    "UNDEVELOPED": "не разработана",
    "DEVELOPING": "в разбуривании",
    "CONTINUING DEVELOPMENT": "продолжение разбуривания",
    "PLATEAU PRODUCTION": "полка добычи",
    "SECOND PLATEAU PRODUCTION": "вторая полка добычи",
    "MATURE PRODUCTION": "зрелая добыча",
    "DECLINING PRODUCTION": "падающая добыча",
    "REJUVENATING": "восстановление добычи",
    "NEARLY DEPLETED": "почти выработана",
    "DEPLETED": "выработана",
    "ABANDONED": "ликвидирована",
    "TEMPORARILY SHUT-IN": "временно остановлена",
    "UNKNOWN": "не указан",
}


def norm(value):
    """Приводит значение к верхнему регистру и убирает лишние пробелы; пропуск даёт пустую строку."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return " ".join(str(value).upper().split())


def tokens(value):
    """Составное значение разбивается на компоненты: 'SALT/FORELAND' -> ('FORELAND', 'SALT')."""
    return tuple(sorted({p.strip() for p in norm(value).split("/") if p.strip()}))


def period_units(value):
    """Какие базовые подразделения покрывает запись периода.

    'A' - одно подразделение, 'A-B' - все от A до B, 'A/B' - объединение частей.
    Незнакомое название даёт пустое множество.
    """
    units = set()
    for part in norm(value).split("/"):
        names = [u for name in part.split("-") if name for u in HIGHER_RANK.get(name, [name])]
        if not names or any(u not in GEO_UNITS for u in names):
            return set()
        idx = [UNIT_ORDER.index(u) for u in names]
        units |= set(UNIT_ORDER[min(idx) : max(idx) + 1])
    return units


def reservoir_age(value):
    """Середина интервала, который покрывает запись, млн лет."""
    units = period_units(value)
    if not units:
        return np.nan
    return (max(GEO_UNITS[u][0] for u in units) + min(GEO_UNITS[u][1] for u in units)) / 2


def unit_weight(value):
    """Точность записи: 1 / число покрытых подразделений. Широкая запись весит меньше."""
    return 1 / max(len(period_units(value)), 1)


def era(value):
    """Преобладающая эра записи периода."""
    units = period_units(value)
    if not units:
        return "Unclassified"
    eras = [GEO_UNITS[u][2] for u in units]
    return max(set(eras), key=eras.count)


def base_rock(value):
    """Основная порода - последнее слово записи литологии."""
    parts = norm(value).split()
    return parts[-1] if parts else ""


def lithology_group(value):
    """Группа пород: Clastic, Carbonate, Siliceous, Igneous/metamorphic или Unclassified."""
    return ROCK_GROUP.get(base_rock(value), "Unclassified")


def status(value):
    """Статус залежи в едином написании (с исправлением опечатки из данных)."""
    v = norm(value)
    return STATUS_FIX.get(v, v)


def stage(value):
    """Стадия разработки по статусу залежи."""
    return STAGE.get(status(value), "Unclassified")


def stage_group(value):
    """Группа стадии для подбора ГРР; нераспознанный статус считается неизвестным."""
    return STAGE_GROUP.get(status(value), "unknown")


# Подписи на русском для интерфейса
LITHOLOGY_RU = {
    "Clastic": "терригенные",
    "Carbonate": "карбонатные",
    "Siliceous": "кремнистые",
    "Igneous/metamorphic": "магматические/метаморфические",
    "Unclassified": "не определена",
}
STAGE_RU = {
    "Early": "ранняя (не разработано / разбуривается)",
    "Plateau": "полка добычи",
    "Mature": "зрелая / падающая добыча",
    "Late": "поздняя / истощено",
    "Shut-in": "временно остановлено",
    "Unknown": "неизвестна",
    "Unclassified": "не определена",
}
