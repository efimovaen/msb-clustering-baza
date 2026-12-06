"""Веб-приложение: кластеризация объектов МСБ по геолого-промысловым параметрам, ранжирование
кандидатов и перечень работ ГРР.

Запуск на своём компьютере:  streamlit run app.py

Разделы (меню слева):
  «Главная»             - цель проекта, шаблон входных данных, описание признаков, порядок работы;
  «Ввод месторождений»  - веса факторов, ручной ввод объекта, загрузка CSV/XLSX, список объектов;
  «Результаты»          - балл приоритета, решения и работы ГРР по объектам, выгрузка.

Правила работы:
  - «Добавить месторождение» переносит объект в список и очищает форму; «Очистить форму» только очищает её;
  - результаты пересчитываются одной кнопкой «Обновить результаты» по текущему списку и текущим весам;
    если после расчёта список или веса изменились, раздел «Результаты» показывает прежний расчёт
    и предупреждение;
  - «Установить ранжирование по умолчанию» возвращает веса 25, 30, 20, 15, 10 (пересчёт - той же кнопкой).

Расчёт выполняют функции пакета msb. Приложение ничего не записывает на диск: список объектов
и последний расчёт хранятся в памяти текущей сессии браузера и исчезают при перезагрузке страницы.
"""

import base64
import hashlib
import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# Версия кода пакета msb и правил. Streamlit Cloud после обновления из GitHub перезапускает app.py,
# но может оставить в памяти сервера прежние модули msb и прежние кэши: тогда они выгружаются здесь.
CODE_VERSION = hashlib.sha1(b"".join(
    p.read_bytes() for p in sorted([*Path(__file__).resolve().parent.glob("msb/*.py"),
                                    *Path(__file__).resolve().parent.glob("config/*")]) if p.is_file())).hexdigest()[:12]
if "msb" in sys.modules and getattr(sys.modules["msb"], "CODE_VERSION", None) != CODE_VERSION:
    for name in [m for m in sys.modules if m == "msb" or m.startswith("msb.")]:
        del sys.modules[name]
    st.cache_resource.clear()
    st.cache_data.clear()

import msb  # noqa: E402

msb.CODE_VERSION = CODE_VERSION

from msb import clusters as cl  # noqa: E402
from msb import dictionaries as dic  # noqa: E402
from msb import report, tables  # noqa: E402
from msb.model import CLUSTER_NAMES, ClusterModel  # noqa: E402
from msb.ranking import DEFAULT_WEIGHTS, FACTORS, KH_FLOOR, LOW, NOT_RATED, PRIORITY, PRIORITY_MIN, RESERVE, RESERVE_MIN  # noqa: E402
from msb.works import CHECK, CONFIDENT, load_rules  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets"
HOME, INPUT, RESULTS = "Главная", "Ввод месторождений", "Результаты"
PAGES = [HOME, INPUT, RESULTS]
FACTOR_COLORS = ["#0079C2", "#3C9BD6", "#7FBDE6", "#B06AB3", "#882485"]
VERDICT_STYLE = {  # цвет текста и фона метки решения
    PRIORITY: ("#1B5E20", "#E3F2E5"),
    RESERVE: ("#7A4B00", "#FFF1D6"),
    LOW: ("#8E1B1B", "#FBE4E4"),
    NOT_RATED: ("#45525E", "#ECEFF2"),
}
CSS = """<style>
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem; }
.msb-logos { display: flex; gap: 18px; align-items: center; justify-content: flex-end; flex-wrap: wrap; }
.msb-logos img { height: 72px; width: auto; }
@media (max-width: 640px) { .msb-logos { justify-content: flex-start; } .msb-logos img { height: 48px; } }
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
.msb-note { border: 1px solid #DCE4EB; border-radius: 12px; padding: 12px 16px; background: #FAFCFD; margin: 10px 0; }
.rc { border: 1px solid #DCE4EB; border-radius: 12px; padding: 12px 14px; margin: 0 0 10px; background: #fff; }
.rc-top { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }
.rc-rank { color: #0079C2; font-weight: 700; }
.rc-name { font-weight: 650; flex: 1 1 auto; }
.badge { border-radius: 999px; padding: 2px 10px; font-size: .82rem; font-weight: 600; white-space: nowrap; }
.rc-score { font-size: 1.6rem; font-weight: 700; margin: 4px 0 6px; }
.rc-score small { font-size: .85rem; color: #526271; font-weight: 400; }
.bar-wrap { position: relative; }
.bar { display: flex; height: 14px; border-radius: 7px; overflow: hidden; background: #EEF2F5; }
.bar span { display: block; height: 100%; }
.mark { position: absolute; top: -4px; bottom: -4px; width: 2px; }
.rc-meta { color: #526271; font-size: .88rem; margin-top: 8px; }
.rc-why { font-size: .9rem; margin-top: 4px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: .85rem; color: #3B4A57; margin: 0 0 10px; }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
.wk { border-left: 3px solid #0079C2; padding: 4px 0 4px 10px; margin: 0 0 10px; }
.wk.check { border-left-color: #F07D00; }
.wk b { display: block; }
.wk span { color: #45525E; font-size: .9rem; }
.wk small { display: block; color: #6B7785; font-size: .78rem; margin-top: 2px; }
</style>"""

st.set_page_config(page_title="Кластеризация объектов МСБ", layout="wide")
ss = st.session_state


# ---------------------------------------------------------------- общие ресурсы: читаются один раз на сервер
@st.cache_resource
def get_model():
    return ClusterModel.load(ROOT / "model")


@st.cache_resource
def get_rules():
    return load_rules()


@st.cache_resource
def case_data():
    return pd.concat([pd.read_csv(DATA / f) for f in ["train.csv", "test.csv"]])


@st.cache_resource
def example():
    return pd.read_csv(DATA / "candidates_example.csv").drop(columns="row_id")


@st.cache_resource
def feature_table():
    return tables.feature_table()


@st.cache_resource
def known_values():
    return tables.known_values(case_data())


@st.cache_resource
def logos_html():
    imgs = "".join(f'<img alt="{alt}" src="data:image/png;base64,{base64.b64encode((ASSETS / name).read_bytes()).decode()}">'
                   for name, alt in [("logo_open_science.png", "Газпром Открытая наука"), ("logo_vniigaz.png", "Газпром ВНИИГАЗ")])
    return f'<div class="msb-logos">{imgs}</div>'


@st.cache_data
def template_file(fmt):
    return tables.to_file({"Месторождения": example(), "Описание признаков": feature_table()}, fmt, "msb_template")


# ---------------------------------------------------------------- состояние сессии и действия кнопок
def init_state():
    ss.setdefault("page", HOME)
    ss.setdefault("weights", dict(DEFAULT_WEIGHTS))  # веса на ползунках
    ss.setdefault("fields", [])  # список объектов: словари со столбцами tables.COLUMNS
    ss.setdefault("version", 0)  # растёт при каждом изменении списка
    ss.setdefault("report", None)  # последний расчёт (msb.report.Report)
    ss.setdefault("upload_round", 0)  # новый номер даёт пустой загрузчик файла
    if ss.get("report_code") != CODE_VERSION:  # расчёт сделан прежней версией кода: показывать его нельзя
        if ss.report is not None:
            flash("info", "Приложение обновлено. Чтобы получить результаты по новой версии, нажмите «Обновить результаты».")
        ss.report = None
        ss.pop("works_object", None)
        ss.report_code = CODE_VERSION


def flash(kind, text):
    ss.flash = (kind, text)


def show_flash():
    if "flash" in ss:
        kind, text = ss.pop("flash")
        getattr(st, kind)(text)


def go_to(page):
    ss.page = page


def refresh():
    """Пересчёт результатов по текущему списку объектов и текущим весам."""
    if not ss.fields:
        flash("warning", "Список месторождений пуст: добавьте хотя бы один объект.")
        ss.page = INPUT
        return
    if sum(ss.weights.values()) <= 0:
        flash("error", "Все веса равны нулю: задайте хотя бы одному фактору вес больше нуля.")
        ss.page = INPUT
        return
    fields = pd.DataFrame(ss.fields, columns=tables.COLUMNS)
    ss.report = report.build(get_model(), fields, ss.weights, get_rules(), ss.version)
    ss.pop("works_object", None)
    ss.page = RESULTS


def results_changes():
    """Что изменилось после последнего расчёта (пустой список - результаты актуальны)."""
    rep, changes = ss.report, []
    if rep is not None and rep.version != ss.version:
        changes.append("список месторождений")
    if rep is not None and rep.weights != ss.weights:
        changes.append("веса факторов")
    return changes


def reset_weights():
    ss.weights = dict(DEFAULT_WEIGHTS)
    for f, v in DEFAULT_WEIGHTS.items():
        ss[f"w_{f}"] = v
    flash("info", "Установлены веса по умолчанию. Чтобы пересчитать рейтинг, нажмите «Обновить результаты».")


def store_weight(f):
    ss.weights = {**ss.weights, f: ss[f"w_{f}"]}


def taken_names():
    return {r["Object"] for r in ss.fields}


def add_records(records, message):
    ss.fields = ss.fields + records
    ss.version += 1
    flash("success", f"{message} Объектов в списке: {len(ss.fields)}. "
                     "Чтобы включить их в рейтинг, нажмите «Обновить результаты».")


def clear_form():
    ss.in_name = ""
    for c in dic.RAW_COLUMNS:
        ss[f"in_{c}"] = None


def suggestions():
    """Подсказки для категориальных полей: значения из данных кейса и из уже введённых объектов."""
    values = {c: list(v) for c, v in known_values().items()}
    for r in ss.fields:
        for c in dic.RAW_CATEGORICAL:
            if r[c] and r[c] not in values[c]:
                values[c].append(r[c])
    return values


def add_field():
    """Кнопка «Добавить месторождение»: проверка формы, перенос объекта в список, очистка формы.
    Значение, которого нет в данных кейса, принимается только после повторного нажатия: так
    недописанный текст не попадает в список по ошибке."""
    rec, missing = {}, []
    for c in dic.RAW_COLUMNS:
        value = ss.get(f"in_{c}")
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(f"«{tables.FEATURES[c][0]}»")
        else:
            rec[c] = dic.norm(value) if c in dic.RAW_CATEGORICAL else float(value)
    if missing:
        flash("error", "Месторождение не добавлено, заполните поля: " + ", ".join(missing) + ".")
        return
    unknown = "; ".join(f"«{tables.FEATURES[c][0]}» — {v}" for c, v in tables.new_values(rec, suggestions()))
    if unknown and ss.get("confirm_new") != unknown:
        ss.confirm_new = unknown
        flash("warning", f"Таких значений нет в данных кейса: {unknown}. Если это не опечатка, нажмите «Добавить "
                         "месторождение» ещё раз; иначе выберите значение из подсказок.")
        return
    ss.pop("confirm_new", None)
    rec["Object"] = tables.unique_name(ss.get("in_name", ""), taken_names())
    add_records([rec], f"Добавлено месторождение «{rec['Object']}».")
    clear_form()


def on_upload():
    file = ss.get(f"upload_{ss.upload_round}")
    if file is None:
        return
    ss.upload_round += 1  # следующий показ загрузчика будет пустым
    try:
        df = tables.read_table(file.name, file.getvalue())
    except Exception as exc:  # noqa: BLE001 - любую ошибку чтения показываем пользователю
        flash("error", f"Не удалось прочитать файл «{file.name}»: {exc}")
        return
    missing = tables.missing_columns(df)
    if missing:
        flash("error", "В файле нет колонок: " + ", ".join(missing) + ". Используйте шаблон с главной страницы.")
    elif df.empty:
        flash("warning", f"В файле «{file.name}» нет строк с объектами.")
    else:
        add_records(tables.to_records(df, taken_names()), f"Из файла «{file.name}» добавлено объектов: {len(df)}.")


def add_example():
    add_records(tables.to_records(example(), taken_names()), "Добавлен пример: пять месторождений из тестовой выборки.")


def delete_selected():
    chosen = set(ss.get("to_delete", []))
    if chosen:
        ss.fields = [r for r in ss.fields if r["Object"] not in chosen]
        ss.version += 1
        ss.to_delete = []
        flash("info", f"Удалено объектов: {len(chosen)}.")


def clear_fields():
    ss.fields = []
    ss.version += 1
    ss.to_delete = []


def is_phone():
    """Вид по умолчанию определяется по заголовку User-Agent браузера."""
    agent = st.context.headers.get("User-Agent") or ""
    return any(k in agent for k in ("Mobi", "Android", "iPhone"))


def esc(x):
    return html.escape(str(x))


# ---------------------------------------------------------------- кнопка с логотипом: возврат на главную
_logo = components.declare_component("logo_button", path=str(ROOT / "components" / "logo_button"))


def logo_button():
    clicked = _logo(key="logo_button", default=None)  # время последнего нажатия
    if clicked and clicked != ss.get("logo_clicked"):
        ss.logo_clicked = clicked
        ss.page = HOME


# ---------------------------------------------------------------- главная
def html_table(head, rows):
    body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>" for r in rows)
    st.markdown(f'<div class="msb-scroll"><table class="msb-table"><thead><tr>'
                f'{"".join(f"<th>{esc(h)}</th>" for h in head)}</tr></thead><tbody>{body}</tbody></table></div>',
                unsafe_allow_html=True)


def page_home():
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.markdown('<div class="msb-title">Кластеризация объектов МСБ по геолого-промысловым параметрам</div>'
                  '<div class="msb-sub">Кейс программы «Газпром Открытая наука», команда «База». Версия MVP.</div>',
                  unsafe_allow_html=True)
    right.markdown(logos_html(), unsafe_allow_html=True)

    st.markdown('<div class="msb-goal"><b>Цель.</b> Разработать алгоритм кластеризации объектов минерально-сырьевой базы '
                '(нефтяных и газовых месторождений) по геолого-промысловым характеристикам для выделения типовых групп '
                'месторождений, схожих по условиям залегания и освоения, для поддержки управленческих решений в области '
                'планирования геологоразведочных работ.<br><br><b>Задача.</b> Разработать интерпретируемую с точки зрения '
                'цели кейса модель кластеризации объектов МСБ.</div>', unsafe_allow_html=True)
    st.write("Модель разбивает объекты МСБ на три кластера по 11 признакам (6 категориальных и 5 числовых) так, чтобы "
             "объекты внутри одного кластера были более похожи друг на друга, чем на объекты из других кластеров. "
             "Для нового месторождения приложение определяет кластер, рассчитывает балл приоритета от 0 до 100 и "
             "предлагает перечень геологоразведочных работ с учётом стадии разработки залежи и типа флюида, со ссылками "
             "на нормативные документы. Отнесение к кластеру, балл и перечень работ являются гипотезами и требуют "
             "проверки специалистами.")
    chips = "".join(f'<span class="msb-chip" style="background:{cl.COLORS[c]}">{c}: {esc(cl.NAMES[c])}</span>'
                    for c in CLUSTER_NAMES)
    st.markdown(f'<div class="msb-chips">{chips}</div>', unsafe_allow_html=True)

    st.markdown('<div class="msb-h">Данные для загрузки</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.write("Данные — информация по объектам МСБ на разных этапах разработки: 6 категориальных и 5 числовых "
                 "признаков (таблица справа). Скачайте шаблон, заполните его (строка на объект) и загрузите в разделе "
                 "«Ввод месторождений». В шаблоне пять примеров из тестовой выборки.")
        fmt = st.radio("Формат шаблона", ["CSV", "XLSX"], horizontal=True, key="template_fmt")
        st.download_button("Скачать шаблон", *template_file(fmt), type="primary", width="stretch", on_click="ignore")
        st.button("Перейти к вводу месторождений", on_click=go_to, args=(INPUT,), width="stretch", key="to_input")
    with right:
        html_table(feature_table().columns, feature_table().itertuples(index=False))

    st.markdown('<div class="msb-h">Как пользоваться</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="msb-flow">'
        '<div class="msb-step"><span class="n">1</span><span class="t">Ввод месторождений</span>'
        '<p>Задайте веса факторов. Введите параметры объекта и нажмите «Добавить месторождение» (форма очистится '
        'для следующего объекта) или загрузите файл CSV/XLSX по шаблону.</p></div>'
        '<div class="msb-arrow">→</div>'
        '<div class="msb-step"><span class="n">2</span><span class="t">Обновить результаты</span>'
        '<p>Единственная кнопка пересчёта: берёт текущий список и текущие веса. Нажимайте её после каждого '
        'изменения списка или весов.</p></div>'
        '<div class="msb-arrow">→</div>'
        '<div class="msb-step"><span class="n">3</span><span class="t">Результаты</span>'
        '<p>Балл и решение по каждому объекту, вклад факторов, работы ГРР, разделённые на уверенные и требующие '
        'проверки, выгрузка в CSV/XLSX.</p></div>'
        '</div>', unsafe_allow_html=True)
    html_table(["Элемент меню слева", "Что делает"], [
        ("Логотип «Газпром Открытая наука»", "Возвращает на главную страницу."),
        ("Главная, Ввод месторождений, Результаты", "Переход между разделами; список объектов и веса сохраняются."),
        ("Установить ранжирование по умолчанию", "Возвращает веса 25, 30, 20, 15 и 10; рейтинг пересчитывается кнопкой "
                                                 "«Обновить результаты»."),
        ("Обновить результаты", "Пересчитывает рейтинг и работы ГРР и открывает раздел «Результаты». Если после "
                                "расчёта изменились список или веса, раздел показывает предупреждение."),
    ])
    weights = ", ".join(f"{FACTORS[f].lower()} — {w}" for f, w in DEFAULT_WEIGHTS.items())
    st.markdown(f'<div class="msb-note"><b>Настройки по умолчанию.</b> Веса факторов: {esc(weights)}. Веса нормируются, '
                f'поэтому важно только их соотношение. Решение: {PRIORITY_MIN} баллов и выше — «Приоритет», от '
                f'{RESERVE_MIN} до {PRIORITY_MIN} — «Резерв», ниже {RESERVE_MIN}, а также при kh в нижних {KH_FLOOR} % '
                f'выборки — «Не выгоден на текущих данных». Выработанные и ликвидированные залежи получают решение '
                f'«Не оценивается»: ГРР для них не планируются.</div>', unsafe_allow_html=True)

    st.markdown('<div class="msb-h">Хранение данных</div>', unsafe_allow_html=True)
    st.write("Приложение не записывает введённые данные на диск и не передаёт их во внешние сервисы. Список объектов "
             "и последний расчёт хранятся в памяти сервера только в течение текущей сессии браузера и удаляются при "
             "перезагрузке страницы или закрытии вкладки. Чтобы сохранить их, выгрузите список или результаты в файл.")

    with st.expander("Кластеры и методика"):
        model = get_model()
        counts = model.ref["Cluster"].value_counts()
        for c in CLUSTER_NAMES:
            st.markdown(f"**{cl.title(c)}**: {counts[c]} объектов обучающей выборки, приоритет кластера "
                        f"{model.params['cluster_priority'][c]:.0f} из 100.")
            st.write(cl.PROFILES[c] + " " + cl.HYPOTHESES[c])
        st.write("Объект относится к кластеру ближайшего медоида по расстоянию Гауэра (K-Medoids, алгоритм PAM, k = 3) "
                 "по девяти признакам. Балл приоритета вычисляется как взвешенное среднее процентилей пяти факторов "
                 "относительно 306 объектов обучающей выборки. Объекты с физически невозможными значениями и с флюидом "
                 "вне области кейса не ранжируются. Кластеры частично перекрываются (коэффициент силуэта 0,216), "
                 "поэтому для объектов вблизи границ применимы гипотезы соседних кластеров.")


# ---------------------------------------------------------------- ввод месторождений
def page_input():
    st.markdown('<div class="msb-h">Ввод месторождений</div>', unsafe_allow_html=True)
    show_flash()

    st.subheader("1. Факторы ранжирования")
    st.caption("Значение фактора — процентиль объекта среди 306 объектов обучающей выборки (0–100). Балл приоритета "
               "равен взвешенному среднему процентилей; веса нормируются. Новые веса применяются кнопкой "
               "«Обновить результаты».")
    st.button("Установить ранжирование по умолчанию", on_click=reset_weights, key="reset_weights_input",
              help="Веса 25, 30, 20, 15 и 10.")
    for col, (f, title) in zip(st.columns(len(FACTORS)), FACTORS.items()):
        if f"w_{f}" not in ss:  # ползунок снова появился на странице: берём сохранённое значение
            ss[f"w_{f}"] = ss.weights[f]
        col.slider(title, 0, 100, step=5, key=f"w_{f}", on_change=store_weight, args=(f,))

    st.subheader("2. Параметры месторождения")
    st.caption("В категориальных полях начните вводить значение и выберите подсказку мышью или стрелками. "
               "Подсказки — значения из данных кейса и уже введённых объектов. Строка «Add» добавляет введённый текст "
               "как новое значение; такое значение нужно подтвердить повторным нажатием «Добавить месторождение». "
               "После добавления форма очищается для следующего месторождения.")
    values = suggestions()
    with st.form("field_form"):
        st.text_input("Название месторождения", key="in_name", placeholder="например, Месторождение А")
        c1, c2, c3 = st.columns(3)
        for col, box in zip(dic.RAW_CATEGORICAL, [c1, c2, c3, c1, c2, c3]):
            ru, kind, _ = tables.FEATURES[col]
            box.selectbox(ru, sorted(values[col]), index=None, key=f"in_{col}", accept_new_options=True,
                          placeholder="начните вводить значение", help=f"Столбец {col}: {kind}.")
        c1, c2, c3 = st.columns(3)
        for col, box in zip(dic.RAW_NUMERIC, [c1, c2, c3, c1, c2]):
            ru, _, unit = tables.FEATURES[col]
            box.number_input(ru, min_value=0.0, value=None, step=1.0, format="%.2f", key=f"in_{col}",
                             placeholder="число", help=f"Столбец {col}, значение {unit}.")
        a, b = st.columns(2)
        a.form_submit_button("Добавить месторождение", type="primary", on_click=add_field, key="add_field", width="stretch")
        b.form_submit_button("Очистить форму", on_click=clear_form, key="clear_form", width="stretch")

    st.subheader("3. Загрузка из файла")
    st.file_uploader("CSV или XLSX с колонками как в шаблоне (колонка Object с названием — по желанию). Объекты "
                     "из файла добавляются к списку.", type=["csv", "xlsx"], key=f"upload_{ss.upload_round}",
                     on_change=on_upload)
    st.button("Добавить пример: 5 месторождений из тестовой выборки", on_click=add_example, key="add_example")

    st.subheader("4. Список месторождений")
    if not ss.fields:
        st.caption("Список пуст. Добавьте месторождение вручную, из файла или пример.")
        return
    fields = pd.DataFrame(ss.fields, columns=tables.COLUMNS)
    names = {"Object": "Месторождение"} | {c: tables.FEATURES[c][0] for c in dic.RAW_COLUMNS}
    st.dataframe(fields.rename(columns=names), hide_index=True)
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    a.multiselect("Удалить из списка", fields["Object"].tolist(), key="to_delete", placeholder="выберите объекты")
    b.button("Удалить выбранные", on_click=delete_selected, width="stretch", key="delete")
    a, b, c = st.columns(3)
    a.button("Обновить результаты", on_click=refresh, type="primary", width="stretch", key="refresh_input")
    b.download_button("Сохранить список (CSV)", *tables.to_file({"Месторождения": fields}, "CSV", "msb_fields"),
                      width="stretch", on_click="ignore")
    c.button("Очистить список", on_click=clear_fields, width="stretch", key="clear_list")


# ---------------------------------------------------------------- результаты
def badge(verdict):
    color, bg = VERDICT_STYLE[verdict]
    return f'<span class="badge" style="color:{color};background:{bg}">{esc(verdict)}</span>'


def pc_chart(rep):
    """График для компьютера: вклад факторов и итоговый балл у конца столбца. Масштабирование,
    перетаскивание и скрытие факторов отключены; на панели оставлено сохранение в PNG."""
    rated = rep.ranked[rep.ranked["Verdict"] != NOT_RATED]
    labels = [f"{s['Место']}. {s['Объект']}" for _, s in rep.summary.loc[rated.index].iterrows()]
    fig = go.Figure()
    for (f, title), color in zip(FACTORS.items(), FACTOR_COLORS):
        fig.add_bar(y=labels, x=rated[f"contrib_{f}"], name=title, orientation="h", marker_color=color,
                    hovertemplate="%{y}<br>" + title + ": %{x:.1f}<extra></extra>")
    fig.add_scatter(x=rated["Score"] + 1.5, y=labels, mode="text", showlegend=False, hoverinfo="skip",
                    text=[tables.num(s, 1) for s in rated["Score"]], textposition="middle right",
                    textfont=dict(size=14, color="#15233A"))
    fig.add_vline(x=PRIORITY_MIN, line_dash="dot", line_color="#2E7D32")
    fig.add_vline(x=RESERVE_MIN, line_dash="dot", line_color="#C62828")
    fig.update_layout(
        barmode="stack", height=110 + 46 * len(labels), margin=dict(l=10, r=10, t=40, b=10), dragmode=False,
        xaxis=dict(title="Балл приоритета (0–100)", range=[0, 112], tickvals=[0, 20, 40, 60, 80, 100], fixedrange=True),
        yaxis=dict(autorange="reversed", fixedrange=True),
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", itemclick=False, itemdoubleclick=False,
                    traceorder="normal"),
    )
    return fig


PLOT_CONFIG = {"displaylogo": False, "modeBarButtons": [["toImage"]], "scrollZoom": False, "doubleClick": False,
               "toImageButtonOptions": {"format": "png", "filename": "msb_ranking", "scale": 2}}


def phone_cards(rep):
    """Вид для телефона: карточка на объект с баллом и полосой вкладов вместо интерактивного графика."""
    legend = "".join(f'<span><i style="background:{c}"></i>{esc(t)}</span>' for t, c in zip(FACTORS.values(), FACTOR_COLORS))
    cards = [f'<div class="legend">{legend}</div>']
    marks = (f'<span class="mark" style="left:{RESERVE_MIN}%;background:#C62828"></span>'
             f'<span class="mark" style="left:{PRIORITY_MIN}%;background:#2E7D32"></span>')
    for idx, row in rep.ranked.iterrows():
        s = rep.summary.loc[idx]
        place = f'<span class="rc-rank">{s["Место"]}</span>' if s["Место"] else ""
        top = f'<div class="rc-top">{place}<span class="rc-name">{esc(s["Объект"])}</span>{badge(row["Verdict"])}</div>'
        if row["Group"] != "Model":
            cards.append(f'<div class="rc">{top}<div class="rc-why">{esc(row["Reason"])}. Кластер не присваивается.</div></div>')
            continue
        if row["Verdict"] == NOT_RATED:  # выработанная или ликвидированная залежь
            cards.append(f'<div class="rc">{top}<div class="rc-meta">Кластер {esc(row["Cluster"])}</div>'
                         f'<div class="rc-why">{esc(row["Reasons"])}.</div></div>')
            continue
        segments = "".join(f'<span style="width:{row[f"contrib_{f}"]:.2f}%;background:{c}"></span>'
                           for f, c in zip(FACTORS, FACTOR_COLORS))
        cards.append(f'<div class="rc">{top}<div class="rc-score">{tables.num(row["Score"], 1)} <small>из 100</small></div>'
                     f'<div class="bar-wrap"><div class="bar">{segments}</div>{marks}</div>'
                     f'<div class="rc-meta">Кластер {esc(row["Cluster"])}, уверенность отнесения {esc(row["Confidence"])}</div>'
                     f'<div class="rc-why">{esc(row["Reasons"])}</div></div>')
    return "".join(cards)


def work_items(items, cls):
    if not items:
        st.caption("Нет работ этой группы.")
        return
    st.markdown("".join(f'<div class="wk {cls}"><b>{esc(w["Работа"])}</b><span>{esc(w["Обоснование"])}</span>'
                        f'<small>{esc(w["Вид ГРР"])} · {esc(w["Источник"])} · {esc(w["Основание"])}</small></div>'
                        for w in items), unsafe_allow_html=True)


def cached(rep, key, make):
    """Графики и файлы строятся при первом показе и хранятся вместе с расчётом."""
    if key not in rep.cache:
        rep.cache[key] = make()
    return rep.cache[key]


def page_results():
    st.markdown('<div class="msb-h">Результаты</div>', unsafe_allow_html=True)
    show_flash()
    rep = ss.report
    if rep is None:
        st.info("Результаты ещё не рассчитаны. Добавьте месторождения и нажмите «Обновить результаты».")
        st.button("Обновить результаты", on_click=refresh, type="primary", key="refresh_results")
        return
    changes = results_changes()
    if changes:
        st.warning(f"После расчёта изменились {' и '.join(changes)}. Ниже показан прежний расчёт.")
        st.button("Обновить результаты", on_click=refresh, type="primary", key="refresh_results")
    ranked, summary = rep.ranked, rep.summary

    counts = ranked["Verdict"].value_counts()
    for box, verdict, label in zip(st.columns(4), [PRIORITY, RESERVE, LOW, NOT_RATED],
                                   ["Приоритет", "Резерв", "Невыгодны на текущих данных", "Не оцениваются"]):
        box.metric(label, int(counts.get(verdict, 0)))

    st.subheader("Балл приоритета")
    if "view" not in ss:
        ss.view = "Телефон" if is_phone() else "Компьютер"
    view = st.radio("Вид", ["Компьютер", "Телефон"], horizontal=True, key="view",
                    help="Вид для телефона показывает карточки объектов вместо графика.")
    if view == "Компьютер":
        if (ranked["Verdict"] != NOT_RATED).any():
            st.plotly_chart(cached(rep, "figure", lambda: pc_chart(rep)), config=PLOT_CONFIG)
            st.caption(f"Пунктирные линии — пороги решений: {PRIORITY_MIN} баллов и выше — приоритет, от {RESERVE_MIN} "
                       f"до {PRIORITY_MIN} — резерв, ниже {RESERVE_MIN} — объект невыгоден на текущих данных. Объект с kh "
                       f"в нижних {KH_FLOOR} % выборки считается невыгодным независимо от балла.")
        table = summary[["Место", "Объект", "Решение"]].assign(
            Балл=ranked["Score"].map(lambda s: tables.num(s, 1) if pd.notna(s) else "—"), Кластер=ranked["Cluster"],
            Уверенность=ranked["Confidence"], Основание=summary["Основание"])
        st.dataframe(table, hide_index=True)
    else:
        st.markdown(cached(rep, "cards", lambda: phone_cards(rep)), unsafe_allow_html=True)
        st.caption(f"Отметки на полосе — пороги решений {RESERVE_MIN} и {PRIORITY_MIN} баллов.")

    st.subheader("Работы ГРР по объектам")
    st.caption("ГРР подбираются по стадии разработки залежи, решению рейтинга и типу флюида; у каждой работы указан "
               "пункт нормативного документа. При решении «Приоритет» предлагаются полевые работы и бурение новых "
               "скважин, при решении «Резерв» — работы по имеющимся данным. Уверенные работы следуют из стадии, "
               "решения и флюида. Работы, требующие проверки, опираются на результат модели (кластер или близость "
               "к границе кластеров) или на неизвестную стадию. Скважинные исследования (ГИС, ГДИС, ГКИ) предлагаются "
               "только в новых скважинах. Контроль разработки и мероприятия по освоению в перечень не входят.")
    st.dataframe(summary[["Место", "Объект", "Решение", "Уверенные", "Требуют проверки", "Главное"]], hide_index=True)
    labels = {idx: f"{s['Место'] + '. ' if s['Место'] else ''}{s['Объект']} — {s['Решение'].lower()}"
              for idx, s in summary.iterrows()}
    chosen = st.selectbox("Объект", list(labels), format_func=labels.get, key="works_object")
    row, items = ranked.loc[chosen], rep.works[chosen]
    if row["Group"] == "Model":
        stage = dic.STAGE_GROUP_RU[row["Stage group"]]
        status = dic.STATUS_RU.get(row["Status"], row["Status"])
        st.markdown(f"{badge(row['Verdict'])} &nbsp;**{esc(cl.title(row['Cluster']))}**, уверенность отнесения "
                    f"{esc(row['Confidence'])}. Стадия: {esc(stage)} (статус залежи «{esc(status)}»), флюид "
                    f"{esc(row['Fluid'])}. Основание решения: {esc(row['Reasons'])}", unsafe_allow_html=True)
    if row["Warnings"]:
        st.warning("Внимание: " + "; ".join(row["Warnings"]))
    for w in (w for w in items if w["Блок"] == report.DECISION):
        st.info(f"**{w['Работа']}.** {w['Обоснование']}")
    rest = [w for w in items if w["Блок"] != report.DECISION]
    if rest:
        if rest[0]["Блок"] == "если объект вернут в план":
            st.markdown("**Работы на случай возврата объекта в план:**")
        a, b = st.columns(2, gap="large")
        for box, level, cls, title in [(a, CONFIDENT, "", "Уверенные"), (b, CHECK, "check", "Требуют проверки")]:
            group = [w for w in rest if w["Надёжность"] == level]
            with box:
                st.markdown(f"**{title} ({len(group)})**")
                work_items(group, cls)
    if row["Group"] == "Model":
        with st.expander("Пять ближайших объектов обучающей выборки"):
            st.dataframe(cached(rep, ("analogs", chosen),
                                lambda: get_model().analogs(rep.fields.loc[chosen, dic.RAW_COLUMNS])), hide_index=True)

    st.subheader("Выгрузка")
    fmt = st.radio("Формат", ["XLSX", "CSV"], horizontal=True, key="export_fmt",
                   help="XLSX содержит листы «Рейтинг» и «Работы ГРР»; CSV — только работы ГРР.")
    sheets = {"Работы ГРР": rep.export} if fmt == "CSV" else {"Рейтинг": summary, "Работы ГРР": rep.export}
    st.download_button("Скачать результаты", *cached(rep, ("file", fmt), lambda: tables.to_file(sheets, fmt, "msb_results")),
                       type="primary", on_click="ignore")


# ---------------------------------------------------------------- каркас страницы
init_state()
st.markdown(CSS, unsafe_allow_html=True)
with st.sidebar:
    logo_button()
    with st.container(border=True):
        st.radio("Разделы", PAGES, key="page", label_visibility="collapsed")
    st.button("Установить ранжирование по умолчанию", on_click=reset_weights, width="stretch", key="reset_weights")
    st.button("Обновить результаты", on_click=refresh, type="primary", width="stretch", key="refresh")
    status = ("ещё не рассчитаны" if ss.report is None else
              "требуют обновления" if results_changes() else "актуальны")
    st.caption(f"Объектов в списке: {len(ss.fields)}. Результаты: {status}.")

{HOME: page_home, INPUT: page_input, RESULTS: page_results}[ss.page]()
