"""Веб-приложение: тип объекта МСБ, ранжирование кандидатов и перечень работ ГРР.

Запуск на своём компьютере:  streamlit run app.py

Разделы (меню слева):
  «Главная»             - цель проекта, шаблон входных данных, описание признаков, порядок работы;
  «Ввод месторождений»  - веса факторов ранжирования, ввод параметров объекта, загрузка CSV/XLSX;
  «Результаты»          - балл приоритета, решения и работы ГРР по объектам, выгрузка.
Под меню две общие кнопки: «Установить ранжирование по умолчанию» и «Обновить результаты».

Расчёт выполняется функциями пакета msb. Приложение ничего не записывает на диск: введённые
объекты хранятся только в памяти текущей сессии браузера (st.session_state) и исчезают
при перезагрузке страницы.
"""

import html
import io
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from msb import clusters as cl
from msb import dictionaries as dic
from msb.model import CLUSTER_NAMES, ClusterModel
from msb.ranking import DEFAULT_WEIGHTS, FACTORS, KH_FLOOR, LOW, NOT_RATED, PRIORITY, PRIORITY_MIN, RESERVE, RESERVE_MIN, rank
from msb.works import CHECK, CONFIDENT, load_rules, propose

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets"

HOME, INPUT, RESULTS = "Главная", "Ввод месторождений", "Результаты"
PAGES = [HOME, INPUT, RESULTS]

st.set_page_config(page_title="Типизация объектов МСБ", layout="wide")

# Признаки входной таблицы: описание из условия кейса, тип и единицы измерения
FEATURES = {
    "Tectonic regime": ("Тектонический режим", "категориальный, несколько значений через «/»", "—"),
    "Hydrocarbon type": ("Тип углеводорода", "категориальный", "—"),
    "Reservoir status": ("Статус разработки пласта", "категориальный", "—"),
    "Structural setting": ("Тип структуры", "категориальный, несколько значений через «/»", "—"),
    "Reservoir period": ("Период", "категориальный", "—"),
    "Lithology": ("Литологический тип", "категориальный", "—"),
    "Depth": ("Глубина залегания", "числовой", "ft"),
    "Thickness (gross average ft)": ("Общая мощность", "числовой", "ft"),
    "Thickness (net pay average ft)": ("Эффективная мощность", "числовой", "ft"),
    "Porosity": ("Пористость", "числовой", "%"),
    "Permeability": ("Проницаемость", "числовой", "мД"),
}
FACTOR_COLORS = ["#0079C2", "#3C9BD6", "#7FBDE6", "#B06AB3", "#882485"]
VERDICT_STYLE = {  # цвет текста и фона метки решения
    PRIORITY: ("#1B5E20", "#E3F2E5"),
    RESERVE: ("#7A4B00", "#FFF1D6"),
    LOW: ("#8E1B1B", "#FBE4E4"),
    NOT_RATED: ("#45525E", "#ECEFF2"),
}

CSS = """
<style>
.msb-h { border-left: 6px solid #0079C2; padding-left: 12px; margin: 18px 0 10px; font-size: 1.5rem;
         font-weight: 650; line-height: 1.25; color: #15233A; }
.msb-title { font-size: clamp(1.7rem, 3.2vw, 2.5rem); font-weight: 700; line-height: 1.12; margin: 4px 0 8px; color: #15233A; }
.msb-sub { color: #526271; font-size: 1.02rem; }
.msb-goal { background: #EAF4FB; border-radius: 12px; padding: 16px 18px; margin: 10px 0; font-size: 1.04rem; }
.msb-goal b { color: #0079C2; }
.msb-chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 4px; }
.msb-chip { border-radius: 999px; padding: 5px 12px; color: #fff; font-size: .9rem; }
.msb-flow { display: flex; flex-wrap: wrap; gap: 10px; align-items: stretch; margin: 6px 0 14px; }
.msb-step { flex: 1 1 230px; border: 1px solid #CFE3F2; border-radius: 12px; padding: 14px 16px; background: #fff; }
.msb-step .n { display: inline-block; width: 28px; height: 28px; border-radius: 50%; background: #0079C2; color: #fff;
               text-align: center; line-height: 28px; font-weight: 700; margin-right: 8px; }
.msb-step .t { font-weight: 650; }
.msb-step p { margin: 8px 0 0; color: #3B4A57; font-size: .95rem; }
.msb-arrow { align-self: center; color: #0079C2; font-size: 1.6rem; font-weight: 700; }
@media (max-width: 760px) { .msb-arrow { display: none; } }
.msb-scroll { overflow-x: auto; }
.msb-table { width: 100%; border-collapse: collapse; font-size: .92rem; }
.msb-table th { text-align: left; background: #F2F6F9; padding: 8px 10px; border-bottom: 1px solid #DCE4EB; }
.msb-table td { padding: 8px 10px; border-bottom: 1px solid #DCE4EB; vertical-align: top; }
.msb-table td:first-child { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .86rem; white-space: nowrap; }
.msb-defaults { border: 1px solid #DCE4EB; border-radius: 12px; padding: 12px 16px; background: #FAFCFD; }
.rc { border: 1px solid #DCE4EB; border-radius: 12px; padding: 12px 14px; margin: 0 0 10px; background: #fff; }
.rc-top { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }
.rc-rank { color: #0079C2; font-weight: 700; }
.rc-name { font-weight: 650; flex: 1 1 auto; }
.badge { border-radius: 999px; padding: 2px 10px; font-size: .82rem; font-weight: 600; white-space: nowrap; }
.rc-score { font-size: 1.6rem; font-weight: 700; margin: 4px 0 6px; }
.rc-score small { font-size: .85rem; color: #526271; font-weight: 400; }
.bar { position: relative; display: flex; height: 14px; border-radius: 7px; overflow: hidden; background: #EEF2F5; }
.bar span { display: block; height: 100%; }
.bar-wrap { position: relative; }
.mark { position: absolute; top: -4px; bottom: -4px; width: 2px; }
.rc-meta { color: #526271; font-size: .88rem; margin-top: 8px; }
.rc-why { font-size: .9rem; margin-top: 4px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: .85rem; color: #3B4A57; margin: 0 0 10px; }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
.wk { border-left: 3px solid #0079C2; padding: 4px 0 4px 10px; margin: 0 0 10px; }
.wk.check { border-left-color: #F07D00; }
.wk b { display: block; }
.wk span { color: #45525E; font-size: .9rem; }
</style>
"""


# ---------------------------------------------------------------- данные и модель (читаются один раз)
@st.cache_resource
def get_model():
    return ClusterModel.load(ROOT / "model")


@st.cache_data
def get_rules():
    return load_rules()


@st.cache_data
def case_data():
    return pd.concat([pd.read_csv(DATA / f) for f in ["train.csv", "test.csv"]])


@st.cache_data
def example_candidates():
    return pd.read_csv(DATA / "candidates_example.csv", index_col="row_id")


@st.cache_data
def known_values():
    """Значения категориальных признаков, встречавшиеся в данных кейса: из них строятся подсказки при вводе."""
    d = case_data()
    return {c: sorted(d[c].dropna().astype(str).str.strip().unique()) for c in dic.RAW_CATEGORICAL}


def num(x, digits=None):
    """Число в русской записи: пробел между разрядами, запятая перед дробной частью."""
    if x is None or pd.isna(x):
        return "—"
    if digits is None:
        digits = 2 if abs(x) < 1 else 1 if abs(x) < 10 else 0
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


@st.cache_data
def feature_table():
    """Таблица признаков для главной страницы и для листа «Описание признаков» в шаблоне XLSX."""
    d = case_data()
    rows = []
    for col, (ru, kind, unit) in FEATURES.items():
        if col in dic.RAW_NUMERIC:
            v = pd.to_numeric(d[col], errors="coerce")
            v = v[v > 0]
            values = f"медиана {num(v.median())}; от {num(v.min())} до {num(v.max())}"
        else:
            parts = d[col].dropna().map(dic.tokens) if "несколько" in kind else d[col].dropna().map(lambda s: (dic.norm(s),))
            counts = parts.explode().value_counts()
            values = f"{len(counts)} значений; чаще всего: " + ", ".join(counts.index[:3])
        rows.append({"Признак": col, "Описание": ru, "Тип": kind, "Единицы": unit, "Значения в данных кейса": values})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- состояние сессии
def init_state():
    ss = st.session_state
    ss.setdefault("page", HOME)
    ss.setdefault("weights", dict(DEFAULT_WEIGHTS))  # веса на ползунках
    ss.setdefault("applied", dict(DEFAULT_WEIGHTS))  # веса, по которым посчитаны результаты
    ss.setdefault("fields", [])  # введённые объекты: словари с колонками Object + исходные признаки
    ss.setdefault("files_done", [])  # уже добавленные файлы, чтобы не добавлять их повторно


def go_to(page):
    st.session_state.page = page


def reset_weights():
    st.session_state.weights = dict(DEFAULT_WEIGHTS)
    for f, v in DEFAULT_WEIGHTS.items():
        st.session_state[f"w_{f}"] = v
    st.session_state.flash = ("info", "Установлены веса по умолчанию. Нажмите «Обновить результаты», чтобы пересчитать рейтинг.")


def apply_weights():
    st.session_state.applied = dict(st.session_state.weights)
    st.session_state.page = RESULTS


def store_weight(f):
    st.session_state.weights[f] = st.session_state[f"w_{f}"]


def unique_name(name):
    names = {r["Object"] for r in st.session_state.fields}
    base = str(name).strip() or f"Месторождение {len(st.session_state.fields) + 1}"
    candidate, i = base, 2
    while candidate in names:
        candidate, i = f"{base} ({i})", i + 1
    return candidate


def object_names(df):
    """Названия объектов: столбец Object/Объект, если он есть, иначе номер строки."""
    for c in ["Object", "Объект", "Name", "Название"]:
        if c in df.columns:
            return df[c].fillna("").astype(str).tolist()
    return [""] * len(df)


def add_rows(df):
    """Добавляет строки таблицы в список объектов сессии."""
    for name, (_, row) in zip(object_names(df), df.iterrows()):
        rec = {"Object": unique_name(name)}
        for c in dic.RAW_CATEGORICAL:
            rec[c] = dic.norm(row.get(c))
        for c in dic.RAW_NUMERIC:
            rec[c] = pd.to_numeric(row.get(c), errors="coerce")
        st.session_state.fields.append(rec)


def add_example():
    add_rows(example_candidates())
    st.session_state.flash = ("success", f"Добавлен пример из пяти месторождений. Всего в списке: {len(st.session_state.fields)}.")


def add_field():
    """Кнопка «Добавить месторождение»: проверяет форму и переносит объект в список."""
    ss = st.session_state
    rec, missing = {"Object": ss.get("in_name", "")}, []
    for c in dic.RAW_CATEGORICAL:
        v = ss.get(f"in_{c}")
        if v is None or not str(v).strip():
            missing.append(FEATURES[c][0])
        else:
            rec[c] = dic.norm(v)
    for c in dic.RAW_NUMERIC:
        v = ss.get(f"in_{c}")
        if v is None:
            missing.append(FEATURES[c][0])
        else:
            rec[c] = float(v)
    if missing:
        ss.flash = ("error", "Заполните поля: " + ", ".join(missing) + ".")
        return
    rec["Object"] = unique_name(rec["Object"])
    ss.fields.append(rec)
    ss.flash = ("success", f"Добавлено: {rec['Object']}. Всего в списке: {len(ss.fields)}.")
    ss["in_name"] = ""
    for c in dic.RAW_COLUMNS:
        ss[f"in_{c}"] = None


def delete_selected():
    chosen = set(st.session_state.get("to_delete", []))
    st.session_state.fields = [r for r in st.session_state.fields if r["Object"] not in chosen]
    st.session_state.to_delete = []


def clear_fields():
    st.session_state.fields = []
    st.session_state.to_delete = []


def fields_frame():
    cols = ["Object"] + dic.RAW_COLUMNS
    if not st.session_state.fields:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(st.session_state.fields)[cols]
    df.index = range(len(df))
    return df


def read_table(uploaded):
    """Читает CSV (разделитель «,» или «;», UTF-8 или Windows-1251, десятичная точка или запятая) или XLSX."""
    raw = uploaded.getvalue()
    if uploaded.name.lower().endswith(".xlsx"):
        df = pd.read_excel(io.BytesIO(raw))
    else:
        for enc in ["utf-8-sig", "cp1251"]:
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    for c in dic.RAW_NUMERIC:
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(" ", "").str.replace(",", "."), errors="coerce")
    return df


def table_file(sheets, fmt, stem):
    """Таблицы для скачивания: CSV (первая таблица) или XLSX (все таблицы на отдельных листах)."""
    if fmt == "CSV":
        first = next(iter(sheets.values()))
        return first.to_csv(index=False).encode("utf-8-sig"), f"{stem}.csv", "text/csv"
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, frame in sheets.items():
            frame.to_excel(xw, sheet_name=name, index=False)
    return buf.getvalue(), f"{stem}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def is_phone():
    """Вид по умолчанию определяется по заголовку User-Agent браузера."""
    try:
        agent = st.context.headers.get("User-Agent", "") or ""
    except Exception:  # noqa: BLE001 - заголовков может не быть (например, в тестах)
        agent = ""
    return any(k in agent for k in ("Mobi", "Android", "iPhone"))


def show_flash():
    if "flash" in st.session_state:
        kind, text = st.session_state.pop("flash")
        getattr(st, kind)(text)


def esc(x):
    return html.escape(str(x))


# ---------------------------------------------------------------- кнопка с логотипом (возврат на главную)
try:
    _logo_component = components.declare_component("logo_button", path=str(ROOT / "components" / "logo_button"))
except Exception:  # noqa: BLE001 - без компонента показываем обычный логотип
    _logo_component = None


def logo_button():
    value = None
    try:
        value = _logo_component(key="logo_button", default=None) if _logo_component else None
    except Exception:  # noqa: BLE001
        _logo_component_fallback()
    if _logo_component is None:
        _logo_component_fallback()
    if value and value != st.session_state.get("logo_clicked"):
        st.session_state.logo_clicked = value
        st.session_state.page = HOME


def _logo_component_fallback():
    st.image(str(ASSETS / "logo_open_science.png"))


# ---------------------------------------------------------------- главная
def page_home():
    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        st.markdown('<div class="msb-title">Типизация объектов МСБ по геолого-промысловым параметрам</div>'
                    '<div class="msb-sub">Кейс программы «Газпром Открытая наука», команда «База». Версия MVP.</div>',
                    unsafe_allow_html=True)
    with right:
        a, b = st.columns([2, 1], vertical_alignment="center")
        a.image(str(ASSETS / "logo_open_science.png"))
        b.image(str(ASSETS / "logo_vniigaz.png"))

    st.markdown(
        '<div class="msb-goal"><b>Цель.</b> Выделить типовые группы нефтяных и газовых месторождений, схожих по '
        'условиям залегания и освоения, и использовать их для поддержки решений при планировании '
        'геологоразведочных работ.</div>', unsafe_allow_html=True)
    st.write("Инструмент относит месторождение к одному из трёх типов (кластеров) по одиннадцати "
             "геолого-промысловым параметрам, рассчитывает балл приоритета от 0 до 100 и предлагает перечень работ ГРР "
             "с обоснованием. Выводы являются гипотезами: экономические показатели в расчёте не используются.")
    chips = "".join(f'<span class="msb-chip" style="background:{cl.COLORS[c]}">{c}: {esc(cl.NAMES[c])}</span>'
                    for c in CLUSTER_NAMES)
    st.markdown(f'<div class="msb-chips">{chips}</div>', unsafe_allow_html=True)

    st.markdown('<div class="msb-h">Данные для загрузки</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.write("Скачайте шаблон, заполните его параметрами своих месторождений (по строке на объект) и загрузите "
                 "в разделе «Ввод месторождений». В шаблоне пять примеров из тестовой выборки.")
        fmt = st.radio("Формат шаблона", ["CSV", "XLSX"], horizontal=True, key="template_fmt")
        tmpl = example_candidates().reset_index(drop=True)[["Object"] + dic.RAW_COLUMNS]
        sheets = {"Месторождения": tmpl, "Описание признаков": feature_table()}
        data, name, mime = table_file(sheets, fmt, "msb_template")
        st.download_button("Скачать шаблон", data, name, mime, type="primary", width="stretch")
        st.button("Перейти к вводу месторождений", on_click=go_to, args=(INPUT,), width="stretch")
    with right:
        rows = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>"
                       for r in feature_table().itertuples(index=False))
        head = "".join(f"<th>{esc(h)}</th>" for h in feature_table().columns)
        st.markdown(f'<div class="msb-scroll"><table class="msb-table"><thead><tr>{head}</tr></thead>'
                    f'<tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)

    st.markdown('<div class="msb-h">Как пользоваться</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="msb-flow">'
        '<div class="msb-step"><span class="n">1</span><span class="t">Ввод месторождений</span>'
        '<p>Задайте веса факторов ранжирования. Введите параметры объекта и нажмите «Добавить месторождение» '
        'или загрузите файл CSV/XLSX по шаблону.</p></div>'
        '<div class="msb-arrow">→</div>'
        '<div class="msb-step"><span class="n">2</span><span class="t">Обновить результаты</span>'
        '<p>Кнопка в меню слева пересчитывает рейтинг и работы ГРР по текущим весам и открывает результаты.</p></div>'
        '<div class="msb-arrow">→</div>'
        '<div class="msb-step"><span class="n">3</span><span class="t">Результаты</span>'
        '<p>Балл и решение по каждому объекту, вклад факторов, работы ГРР с разделением на уверенные и '
        'требующие проверки, выгрузка в CSV/XLSX.</p></div>'
        '</div>', unsafe_allow_html=True)
    controls = [
        ("Логотип «Газпром Открытая наука»", "Возвращает на главную страницу."),
        ("Меню: Главная, Ввод месторождений, Результаты", "Переход между разделами; введённые данные сохраняются."),
        ("Установить ранжирование по умолчанию", "Возвращает веса факторов к значениям 25, 30, 20, 15 и 10."),
        ("Обновить результаты", "Применяет текущие веса: пересчитываются балл, график, решения и работы ГРР."),
    ]
    rows = "".join(f"<tr><td>{esc(a)}</td><td>{esc(b)}</td></tr>" for a, b in controls)
    st.markdown(f'<div class="msb-scroll"><table class="msb-table"><thead><tr><th>Элемент меню слева</th>'
                f'<th>Что делает</th></tr></thead><tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)
    weights = ", ".join(f"{FACTORS[f].lower()} — {w}" for f, w in DEFAULT_WEIGHTS.items())
    st.markdown(
        f'<div class="msb-defaults"><b>Настройки по умолчанию.</b> Веса факторов: {esc(weights)}. Веса нормируются, '
        f'поэтому важно только их соотношение. Решение: {PRIORITY_MIN} баллов и выше — «Приоритет», '
        f'от {RESERVE_MIN} до {PRIORITY_MIN} — «Резерв», ниже {RESERVE_MIN}, а также при kh в нижних {KH_FLOOR} % '
        f'выборки — «Не выгоден на текущих данных».</div>', unsafe_allow_html=True)

    st.markdown('<div class="msb-h">Хранение данных</div>', unsafe_allow_html=True)
    st.write("Приложение не записывает введённые данные на диск и не передаёт их во внешние сервисы. Список объектов "
             "хранится в памяти сервера только в течение текущей сессии браузера и удаляется при перезагрузке "
             "страницы или закрытии вкладки. Чтобы сохранить список или результаты, выгрузите их в CSV или XLSX.")

    with st.expander("Три типа объектов и методика"):
        model = get_model()
        counts = model.ref["Cluster"].value_counts()
        for c in CLUSTER_NAMES:
            st.markdown(f"**{cl.title(c)}**: {counts[c]} объектов обучающей выборки, приоритет типа "
                        f"{model.params['cluster_priority'][c]:.0f} из 100.")
            st.write(cl.PROFILES[c] + " " + cl.HYPOTHESES[c])
        st.markdown(
            "Объект относится к кластеру ближайшего медоида по расстоянию Гауэра (K-Medoids, алгоритм PAM, k = 3) "
            "по девяти признакам. Балл приоритета вычисляется как взвешенное среднее процентилей пяти факторов "
            "относительно 306 объектов обучающей выборки. Объекты с физически невозможными значениями и с флюидом "
            "вне области кейса не ранжируются. Кластеры частично перекрываются (коэффициент силуэта 0,216), поэтому "
            "для объектов вблизи границ применимы гипотезы соседних кластеров.")


# ---------------------------------------------------------------- ввод месторождений
def page_input():
    st.markdown('<div class="msb-h">Ввод месторождений</div>', unsafe_allow_html=True)
    show_flash()

    st.subheader("1. Факторы ранжирования")
    st.caption("Значение фактора — процентиль объекта среди 306 объектов обучающей выборки (0–100). Балл приоритета "
               "равен взвешенному среднему процентилей; веса нормируются. Новые веса применяются после нажатия "
               "«Обновить результаты» в меню слева.")
    cols = st.columns(len(FACTORS))
    for col, (f, title) in zip(cols, FACTORS.items()):
        key = f"w_{f}"
        if key not in st.session_state:
            st.session_state[key] = st.session_state.weights[f]
        col.slider(title, 0, 100, step=5, key=key, on_change=store_weight, args=(f,))
    if st.session_state.weights != st.session_state.applied:
        st.info("Веса изменены. Нажмите «Обновить результаты», чтобы пересчитать рейтинг.")

    st.subheader("2. Параметры месторождения")
    st.caption("В категориальных полях начните вводить значение: появятся подсказки из данных кейса. "
               "Если подходящего значения нет, введите своё и нажмите Enter.")
    values = known_values()
    for r in st.session_state.fields:  # значения, введённые в этой сессии, тоже попадают в подсказки
        for c in dic.RAW_CATEGORICAL:
            if r[c] and r[c] not in values[c]:
                values[c] = sorted(values[c] + [r[c]])
    with st.form("field_form", border=True):
        st.text_input("Название месторождения", key="in_name", placeholder="например, Месторождение А")
        c1, c2, c3 = st.columns(3)
        for col, box in zip(dic.RAW_CATEGORICAL, [c1, c1, c2, c2, c3, c3]):
            ru, kind, _ = FEATURES[col]
            box.selectbox(f"{ru} ({col})", values[col], index=None, key=f"in_{col}", accept_new_options=True,
                          placeholder="начните вводить значение", help=f"Признак {col}: {kind}.")
        boxes = st.columns(len(dic.RAW_NUMERIC))
        for col, box in zip(dic.RAW_NUMERIC, boxes):
            ru, _, unit = FEATURES[col]
            box.number_input(f"{ru}, {unit}", min_value=0.0, value=None, step=1.0, format="%.2f", key=f"in_{col}",
                             placeholder="число")
        st.form_submit_button("Добавить месторождение", type="primary", on_click=add_field, key="add_field")

    st.subheader("3. Загрузка из файла")
    uploaded = st.file_uploader("Загрузить CSV/XLSX с колонками как в шаблоне (колонка Object с названием — по желанию)",
                                type=["csv", "xlsx"], key="upload")
    if uploaded is not None:
        file_key = getattr(uploaded, "file_id", None) or f"{uploaded.name}:{uploaded.size}"
        if file_key not in st.session_state.files_done:
            st.session_state.files_done.append(file_key)
            try:
                df = read_table(uploaded)
            except Exception as exc:  # noqa: BLE001 - любую ошибку чтения показываем пользователю
                st.error(f"Не удалось прочитать файл: {exc}")
            else:
                missing = [c for c in dic.RAW_COLUMNS if c not in df.columns]
                if missing:
                    st.error("В файле нет колонок: " + ", ".join(missing) + ". Используйте шаблон с главной страницы.")
                else:
                    add_rows(df)
                    st.success(f"Из файла добавлено объектов: {len(df)}. Всего в списке: {len(st.session_state.fields)}.")
    st.button("Добавить пример: 5 месторождений из тестовой выборки", on_click=add_example, key="add_example")

    st.subheader("Список месторождений")
    df = fields_frame()
    if df.empty:
        st.caption("Список пуст. Добавьте месторождение вручную, из файла или пример.")
        return
    view = df.rename(columns={"Object": "Месторождение"} | {c: FEATURES[c][0] for c in dic.RAW_COLUMNS})
    st.dataframe(view, hide_index=True)
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    a.multiselect("Удалить из списка", df["Object"].tolist(), key="to_delete", placeholder="выберите объекты")
    b.button("Удалить выбранные", on_click=delete_selected, width="stretch")
    a, b, c = st.columns(3)
    a.button("Показать результаты", on_click=apply_weights, type="primary", width="stretch", key="show_results")
    data, name, mime = table_file({"Месторождения": df}, "CSV", "msb_fields")
    b.download_button("Сохранить список (CSV)", data, name, mime, width="stretch")
    c.button("Очистить список", on_click=clear_fields, width="stretch")


# ---------------------------------------------------------------- результаты
def badge(verdict):
    color, bg = VERDICT_STYLE[verdict]
    return f'<span class="badge" style="color:{color};background:{bg}">{esc(verdict)}</span>'


def pc_chart(ranked, names):
    """График для компьютера: вклад факторов в балл, итоговый балл подписан у конца столбца.
    Масштабирование, перетаскивание и скрытие факторов отключены; оставлено сохранение в PNG."""
    rated = ranked[ranked["Group"] == "Model"]
    labels = [f"{int(rank_)}. {names[i]}" for i, rank_ in zip(rated.index, rated["Rank"])]
    fig = go.Figure()
    for (f, title), color in zip(FACTORS.items(), FACTOR_COLORS):
        fig.add_bar(y=labels, x=rated[f"contrib_{f}"], name=title, orientation="h", marker_color=color,
                    hovertemplate="%{y}<br>" + title + ": %{x:.1f}<extra></extra>")
    fig.add_trace(go.Scatter(x=rated["Score"] + 1.5, y=labels, mode="text", showlegend=False, hoverinfo="skip",
                             text=[num(s, 1) for s in rated["Score"]], textposition="middle right",
                             textfont=dict(size=14, color="#15233A")))
    fig.add_vline(x=PRIORITY_MIN, line_dash="dot", line_color="#2E7D32")
    fig.add_vline(x=RESERVE_MIN, line_dash="dot", line_color="#C62828")
    fig.update_layout(
        barmode="stack", height=110 + 46 * len(labels), margin=dict(l=10, r=10, t=40, b=10), dragmode=False,
        xaxis=dict(title="Балл приоритета (0–100)", range=[0, 112], tickvals=[0, 20, 40, 60, 80, 100], fixedrange=True),
        yaxis=dict(autorange="reversed", fixedrange=True),
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", itemclick=False, itemdoubleclick=False),
    )
    config = {"displaylogo": False, "modeBarButtons": [["toImage"]], "scrollZoom": False, "doubleClick": False,
              "toImageButtonOptions": {"format": "png", "filename": "msb_ranking", "scale": 2}}
    st.plotly_chart(fig, config=config)


def phone_cards(ranked, names):
    """Вид для телефона: карточка на объект с баллом и полосой вкладов, без интерактивного графика."""
    legend = "".join(f'<span><i style="background:{c}"></i>{esc(t)}</span>' for t, c in zip(FACTORS.values(), FACTOR_COLORS))
    cards = [f'<div class="legend">{legend}</div>']
    for idx, row in ranked.iterrows():
        place = "" if pd.isna(row["Rank"]) else f'<span class="rc-rank">{int(row["Rank"])}</span>'
        top = f'<div class="rc-top">{place}<span class="rc-name">{esc(names[idx])}</span>{badge(row["Verdict"])}</div>'
        if row["Group"] != "Model":
            cards.append(f'<div class="rc">{top}<div class="rc-why">{esc(row["Reason"])}. Кластер не присваивается.</div></div>')
            continue
        segments = "".join(f'<span style="width:{row[f"contrib_{f}"]:.2f}%;background:{c}"></span>'
                           for f, c in zip(FACTORS, FACTOR_COLORS))
        marks = (f'<span class="mark" style="left:{RESERVE_MIN}%;background:#C62828"></span>'
                 f'<span class="mark" style="left:{PRIORITY_MIN}%;background:#2E7D32"></span>')
        cards.append(
            f'<div class="rc">{top}<div class="rc-score">{num(row["Score"], 1)} <small>из 100</small></div>'
            f'<div class="bar-wrap"><div class="bar">{segments}</div>{marks}</div>'
            f'<div class="rc-meta">Кластер {esc(row["Cluster"])}, уверенность отнесения {esc(row["Confidence"])}</div>'
            f'<div class="rc-why">{esc(row["Reasons"])}</div></div>')
    st.markdown("".join(cards), unsafe_allow_html=True)


def work_items(items, cls):
    if not items:
        st.caption("Нет работ этой группы.")
        return
    st.markdown("".join(f'<div class="wk {cls}"><b>{esc(w["Работа"])}</b><span>{esc(w["Обоснование"])}</span></div>'
                        for w in items), unsafe_allow_html=True)


def page_results():
    st.markdown('<div class="msb-h">Результаты</div>', unsafe_allow_html=True)
    show_flash()
    df = fields_frame()
    if df.empty:
        st.info("Список месторождений пуст.")
        st.button("Перейти к вводу месторождений", on_click=go_to, args=(INPUT,), type="primary")
        return
    if st.session_state.weights != st.session_state.applied:
        st.info("Веса факторов изменены, но ещё не применены. Нажмите «Обновить результаты» в меню слева.")

    model = get_model()
    try:
        pred = model.predict(df)
        ranked = rank(model, pred, st.session_state.applied)
    except ValueError as exc:
        st.error(str(exc))
        return
    names = df["Object"]

    counts = ranked["Verdict"].value_counts()
    m = st.columns(4)
    for box, verdict, label in zip(m, [PRIORITY, RESERVE, LOW, NOT_RATED],
                                   ["Приоритет", "Резерв", "Невыгодны на текущих данных", "Не оцениваются"]):
        box.metric(label, int(counts.get(verdict, 0)))

    st.subheader("Балл приоритета")
    if "view" not in st.session_state:
        st.session_state.view = "Телефон" if is_phone() else "Компьютер"
    view = st.radio("Вид", ["Компьютер", "Телефон"], horizontal=True, key="view",
                    help="Вид для телефона показывает карточки объектов вместо интерактивного графика.")
    if view == "Компьютер":
        if (ranked["Group"] == "Model").any():
            pc_chart(ranked, names)
            st.caption(f"Пунктирные линии — пороги решений: {PRIORITY_MIN} баллов и выше — приоритет, от {RESERVE_MIN} "
                       f"до {PRIORITY_MIN} — резерв, ниже {RESERVE_MIN} — объект невыгоден на текущих данных. Объект с kh "
                       f"в нижних {KH_FLOOR} % выборки считается невыгодным независимо от балла.")
        table = pd.DataFrame({
            "Место": ranked["Rank"].map(lambda r: "" if pd.isna(r) else str(int(r))),
            "Объект": [names[i] for i in ranked.index],
            "Решение": ranked["Verdict"],
            "Балл": ranked["Score"].round(1),
            "Кластер": ranked["Cluster"],
            "Уверенность": ranked["Confidence"],
            "Основание": ranked["Reasons"],
        })
        st.dataframe(table, hide_index=True)
    else:
        phone_cards(ranked, names)
        st.caption(f"Отметки на полосе — пороги решений {RESERVE_MIN} и {PRIORITY_MIN} баллов.")

    # ---------------- работы ГРР
    st.subheader("Работы ГРР по объектам")
    st.caption("Уверенные работы следуют из параметров самого объекта (сработало правило по его признакам). "
               "Работы, требующие проверки, перенесены из типового пакета кластера по аналогии с похожими объектами.")
    works, summary, export = {}, [], []
    for idx, row in ranked.iterrows():
        verdict = row["Verdict"] if row["Group"] == "Model" else None
        items = propose(df.loc[idx], row, get_rules(), verdict)
        works[idx] = items
        rest = [w for w in items if w["Блок"] != "решение"]
        decision = [w for w in items if w["Блок"] == "решение"]
        summary.append({
            "Место": "" if pd.isna(row["Rank"]) else str(int(row["Rank"])),
            "Объект": names[idx], "Решение": row["Verdict"],
            "Уверенные": sum(w["Надёжность"] == CONFIDENT for w in rest),
            "Требуют проверки": sum(w["Надёжность"] == CHECK for w in rest),
            "Главное": (decision or rest or [{"Работа": "—"}])[0]["Работа"],
        })
        for w in items:
            export.append({"Место": row["Rank"], "Объект": names[idx], "Решение": row["Verdict"],
                           "Балл": round(row["Score"], 1) if pd.notna(row["Score"]) else None, "Кластер": row["Cluster"],
                           "Уверенность отнесения": row["Confidence"], "Блок": w["Блок"], "Надёжность": w["Надёжность"],
                           "Работа": w["Работа"], "Обоснование": w["Обоснование"]})
    st.dataframe(pd.DataFrame(summary), hide_index=True)

    labels = {idx: f"{s['Место'] + '. ' if s['Место'] else ''}{names[idx]} — {row['Verdict'].lower()}"
              for (idx, row), s in zip(ranked.iterrows(), summary)}
    chosen = st.selectbox("Объект", list(labels), format_func=labels.get, key="works_object")
    row, items = ranked.loc[chosen], works[chosen]
    if row["Group"] == "Model":
        st.markdown(f"{badge(row['Verdict'])} &nbsp;**{esc(cl.title(row['Cluster']))}**, уверенность отнесения "
                    f"{esc(row['Confidence'])}. Основание: {esc(row['Reasons'])}", unsafe_allow_html=True)
    if row["Warnings"]:
        st.warning("Внимание: " + "; ".join(row["Warnings"]))
    for w in (w for w in items if w["Блок"] == "решение"):
        st.info(f"**{w['Работа']}.** {w['Обоснование']}")
    rest = [w for w in items if w["Блок"] != "решение"]
    if rest:
        if rest[0]["Блок"] == "если объект вернут в план":
            st.markdown("**Работы на случай возврата объекта в план:**")
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown(f"**Уверенные ({sum(w['Надёжность'] == CONFIDENT for w in rest)})**")
            work_items([w for w in rest if w["Надёжность"] == CONFIDENT], "")
        with b:
            st.markdown(f"**Требуют проверки ({sum(w['Надёжность'] == CHECK for w in rest)})**")
            work_items([w for w in rest if w["Надёжность"] == CHECK], "check")
    if row["Group"] == "Model":
        with st.expander("Пять ближайших объектов обучающей выборки"):
            st.dataframe(model.analogs(df.loc[chosen, dic.RAW_COLUMNS]), hide_index=True)

    st.subheader("Выгрузка")
    fmt = st.radio("Формат", ["XLSX", "CSV"], horizontal=True, key="export_fmt",
                   help="XLSX содержит два листа: рейтинг и работы ГРР; CSV — только работы ГРР с рейтингом.")
    rating = pd.DataFrame(summary).assign(Балл=[round(s, 1) if pd.notna(s) else None for s in ranked["Score"]],
                                          Основание=ranked["Reasons"].tolist())
    sheets = {"Работы ГРР": pd.DataFrame(export), "Рейтинг": rating} if fmt == "CSV" else \
        {"Рейтинг": rating, "Работы ГРР": pd.DataFrame(export)}
    data, name, mime = table_file(sheets, fmt, "msb_results")
    st.download_button("Скачать результаты", data, name, mime, type="primary")


# ---------------------------------------------------------------- каркас страницы
init_state()
st.markdown(CSS, unsafe_allow_html=True)
with st.sidebar:
    logo_button()
    with st.container(border=True):
        st.radio("Разделы", PAGES, key="page", label_visibility="collapsed")
    st.button("Установить ранжирование по умолчанию", on_click=reset_weights, width="stretch", key="reset_weights")
    st.button("Обновить результаты", on_click=apply_weights, type="primary", width="stretch", key="refresh")
    st.caption(f"Объектов в списке: {len(st.session_state.fields)}")

{HOME: page_home, INPUT: page_input, RESULTS: page_results}[st.session_state.page]()
