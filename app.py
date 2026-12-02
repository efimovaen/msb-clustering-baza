"""Веб-приложение: тип объекта МСБ, ранжирование кандидатов на разработку и работы ГРР.

Запуск на своём компьютере:  streamlit run app.py

Вся расчётная часть - в пакете msb; здесь только интерфейс:
  вкладка «Ранжирование кандидатов» - список объектов из CSV или пример;
  вкладка «Один объект» - форма для одного объекта;
  вкладка «Кластеры и метод» - описание типов и ограничений.
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from msb import clusters as cl
from msb import dictionaries as dic
from msb.model import CLUSTER_NAMES, ClusterModel
from msb.ranking import DEFAULT_WEIGHTS, FACTORS, LOW, NOT_RATED, PRIORITY, RESERVE, rank
from msb.works import load_rules, propose

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

st.set_page_config(page_title="Типизация объектов МСБ", layout="wide")

FIELD_RU = {
    "Tectonic regime": "Тектонический режим",
    "Hydrocarbon type": "Тип флюида",
    "Reservoir status": "Статус залежи",
    "Structural setting": "Структурная обстановка",
    "Depth": "Глубина, ft",
    "Reservoir period": "Геологический период",
    "Lithology": "Литология",
    "Thickness (gross average ft)": "Общая толщина, ft",
    "Thickness (net pay average ft)": "Эффективная толщина, ft",
    "Porosity": "Пористость, %",
    "Permeability": "Проницаемость, мД",
}
OTHER = "Другое значение…"


# ---------------------------------------------------------------- загрузка модели и справочников
# st.cache_* - чтобы не читать файлы заново при каждом действии пользователя
@st.cache_resource
def get_model():
    return ClusterModel.load(ROOT / "model")


@st.cache_data
def get_rules():
    return load_rules()


@st.cache_data
def known_values():
    frames = [pd.read_csv(DATA / f) for f in ["train.csv", "test.csv"]]
    allv = pd.concat(frames)
    return {c: sorted(allv[c].dropna().astype(str).unique()) for c in dic.RAW_CATEGORICAL}


@st.cache_data
def example_candidates():
    return pd.read_csv(DATA / "candidates_example.csv", index_col="row_id")


def read_table(uploaded):
    """Читает CSV как из Excel, так и из Python: разделитель «,» или «;», кодировка UTF-8 или Windows-1251,
    десятичная точка или запятая."""
    raw = uploaded.getvalue()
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


def object_names(df):
    """Названия объектов: столбец Object/Объект, если он есть, иначе номер строки."""
    for c in ["Object", "Объект", "Name", "Название"]:
        if c in df.columns:
            return df[c].astype(str)
    if "row_id" in df.columns:
        return "Объект " + df["row_id"].astype(str)
    return pd.Series([f"Объект {i + 1}" for i in range(len(df))], index=df.index)


def template_csv():
    """Шаблон для загрузки: пример из пяти кандидатов в нужном формате."""
    t = example_candidates().reset_index(drop=True)
    return t[["Object"] + dic.RAW_COLUMNS].to_csv(index=False).encode("utf-8-sig")


def fmt(x, digits=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:,.{digits}f}".replace(",", " ")


def works_block(raw_row, pred_row, verdict=None):
    """Выводит работы ГРР по объекту; для невыгодного объекта работы идут отдельным списком."""
    items = propose(raw_row, pred_row, get_rules(), verdict)
    main = [w for w in items if w["Блок"] in ("решение", "работы")]
    later = [w for w in items if w["Блок"] == "если объект вернут в план"]
    for w in main:
        st.markdown(f"**{w['Работа']}**  \n{w['Обоснование']}  \n<small>{w['Источник']}</small>", unsafe_allow_html=True)
    if later:
        st.markdown("**Если объект всё же вернут в план:**")
        for w in later:
            st.markdown(f"- {w['Работа']}. <small>{w['Обоснование']}</small>", unsafe_allow_html=True)
    return items


def contributions_chart(ranked, names):
    """Столбчатая диаграмма: из каких факторов сложился балл каждого объекта."""
    rated = ranked[ranked["Group"] == "Model"]
    labels = [names[i] for i in rated.index]
    colors = ["#0079C2", "#3C9BD6", "#7FBDE6", "#B06AB3", "#882485"]
    fig = go.Figure()
    for (f, title), color in zip(FACTORS.items(), colors):
        fig.add_bar(y=labels, x=rated[f"contrib_{f}"], name=title, orientation="h", marker_color=color,
                    hovertemplate="%{y}<br>" + title + ": %{x:.1f}<extra></extra>")
    fig.update_layout(
        barmode="stack", height=90 + 46 * len(labels), margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title="Балл приоритета (0–100)", range=[0, 100]),
        yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.08, x=0),
    )
    fig.add_vline(x=60, line_dash="dot", line_color="#2E7D32")
    fig.add_vline(x=40, line_dash="dot", line_color="#C62828")
    return fig


def distance_chart(pred_row):
    """Расстояния объекта до трёх медоидов: чем короче столбец, тем ближе тип."""
    d = [pred_row[f"d_{c}"] for c in CLUSTER_NAMES]
    fig = go.Figure(go.Bar(x=CLUSTER_NAMES, y=d, marker_color=[cl.COLORS[c] for c in CLUSTER_NAMES],
                           text=[f"{v:.3f}" for v in d], textposition="outside"))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Расстояние Гауэра до медоида")
    return fig


# ---------------------------------------------------------------- страница
model = get_model()

st.title("Типизация объектов МСБ по геолого-промысловым параметрам")
st.caption(
    "Кейс программы «Газпром Открытая наука», команда «База». Ранжирование кандидатов и перечни работ ГРР "
    "основаны на гипотезах, полученных из геолого-промысловых признаков объектов; экономическая оценка не выполняется."
)

tab_rank, tab_one, tab_about = st.tabs(["Ранжирование кандидатов", "Один объект", "Кластеры и метод"])

# ================================================================ вкладка: ранжирование кандидатов
with tab_rank:
    left, right = st.columns([2, 1])
    with left:
        source = st.radio("Кандидаты", ["Пример: 5 кандидатов из тестовой выборки", "Загрузить свой CSV"], horizontal=True)
    with right:
        st.download_button("Скачать шаблон CSV", template_csv(), "candidates_template.csv", "text/csv")

    data = None
    if source.startswith("Пример"):
        data = example_candidates()
    else:
        uploaded = st.file_uploader("CSV с колонками как в train.csv и, по желанию, колонкой Object", type=["csv"])
        if uploaded is not None:
            try:
                data = read_table(uploaded)
            except Exception as exc:  # noqa: BLE001 - любую ошибку чтения показываем пользователю
                st.error(f"Не удалось прочитать файл: {exc}")

    with st.expander("Веса факторов ранжирования", expanded=False):
        st.caption("Значение каждого фактора равно процентилю объекта среди 306 объектов обучающей выборки (0–100). "
                   "Балл приоритета вычисляется как взвешенное среднее; веса нормируются, поэтому их сумма может быть любой.")
        cols = st.columns(len(FACTORS))
        weights = {f: c.slider(title, 0, 100, DEFAULT_WEIGHTS[f], 5, key=f"w_{f}")
                   for c, (f, title) in zip(cols, FACTORS.items())}

    if data is not None:
        try:
            pred = model.predict(data)
            ranked = rank(model, pred, weights)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        names = object_names(data)

        counts = ranked["Verdict"].value_counts()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Приоритет", int(counts.get(PRIORITY, 0)))
        m2.metric("Резерв", int(counts.get(RESERVE, 0)))
        m3.metric("Невыгодны на текущих данных", int(counts.get(LOW, 0)))
        m4.metric("Не оцениваются", int(counts.get(NOT_RATED, 0)))

        table = pd.DataFrame(
            {
                "Место": ranked["Rank"].map(lambda r: "" if pd.isna(r) else str(int(r))),
                "Объект": [names[i] for i in ranked.index],
                "Решение": ranked["Verdict"],
                "Балл": ranked["Score"].round(1),
                "Кластер": ranked["Cluster"],
                "Уверенность": ranked["Confidence"],
                "Основание": ranked["Reasons"],
                "kh, мД·ft": ranked["kh"].round(0),
                "φh, ft": ranked["phih"].round(1),
                "Глубина, ft": ranked["Depth"],
                "Флюид": ranked["Fluid"],
            }
        )
        st.dataframe(table, hide_index=True)
        st.plotly_chart(contributions_chart(ranked, names))
        st.caption("Пунктирные линии соответствуют порогам решений: 60 баллов и выше — приоритет, от 40 до 60 — резерв, "
                   "ниже 40 — объект невыгоден на текущих данных. Объект с kh в нижних 10 % выборки считается "
                   "невыгодным независимо от балла.")

        st.subheader("Работы ГРР по объектам")
        export = []
        for idx, row in ranked.iterrows():
            place = "" if pd.isna(row["Rank"]) else f"{int(row['Rank'])}. "
            head = f"{place}{names[idx]}: {row['Verdict'].lower()}"
            if row["Group"] == "Model":
                head += f", {cl.title(row['Cluster'])}"
            with st.expander(head, expanded=bool(row["Rank"] == 1)):
                if row["Warnings"]:
                    st.warning("Внимание: " + "; ".join(row["Warnings"]))
                if row["Group"] == "Model":
                    st.markdown(f"**Основание:** {row['Reasons']}")
                items = works_block(data.loc[idx], row, row["Verdict"])
                export.append(
                    {"Объект": names[idx], "Место": row["Rank"], "Решение": row["Verdict"], "Балл": row["Score"],
                     "Кластер": row["Cluster"], "Основание": row["Reasons"],
                     "Работы": " | ".join(w["Работа"] for w in items)}
                )
        st.download_button(
            "Скачать рейтинг и работы (CSV)",
            pd.DataFrame(export).to_csv(index=False).encode("utf-8-sig"),
            "ranking.csv",
            "text/csv",
        )

# ================================================================ вкладка: один объект
with tab_one:
    st.write("Введите параметры объекта. Списки значений составлены по обучающей и тестовой выборкам; если нужного "
             "значения нет, выберите «Другое значение…» и укажите его в поле под списком.")
    values = known_values()
    default = example_candidates().iloc[0]
    with st.form("one_object"):
        c1, c2, c3 = st.columns(3)
        entered = {}
        for col, box in zip(dic.RAW_CATEGORICAL, [c1, c1, c2, c2, c3, c3]):
            opts = values[col] + [OTHER]
            idx = opts.index(default[col]) if default[col] in opts else 0
            choice = box.selectbox(FIELD_RU[col], opts, index=idx, key=f"sel_{col}")
            custom = box.text_input(f"{FIELD_RU[col]}: своё значение", key=f"txt_{col}",
                                    label_visibility="collapsed", placeholder="своё значение, если выбрано «Другое»")
            entered[col] = custom.strip().upper() if choice == OTHER else choice
        n1, n2, n3, n4, n5 = st.columns(5)
        for col, box in zip(dic.RAW_NUMERIC, [n1, n2, n3, n4, n5]):
            entered[col] = box.number_input(FIELD_RU[col], value=float(default[col]), step=1.0, format="%.2f")
        submitted = st.form_submit_button("Определить тип и работы", type="primary")

    if submitted:
        raw = pd.DataFrame([entered])[dic.RAW_COLUMNS]
        pred = model.predict(raw)
        ranked = rank(model, pred, {f: st.session_state.get(f"w_{f}", DEFAULT_WEIGHTS[f]) for f in FACTORS})
        row = ranked.iloc[0]
        if row["Group"] != "Model":
            st.error(f"{'Ошибка в данных' if row['Group'] == 'Invalid data' else 'Объект вне области кейса'}: {row['Reason']}. "
                     "Кластер не присваивается.")
            works_block(raw.iloc[0], row)
        else:
            if row["Warnings"]:
                st.warning("Внимание: " + "; ".join(row["Warnings"]))
            a, b, c, d = st.columns(4)
            a.metric("Кластер", row["Cluster"])
            b.metric("Уверенность", row["Confidence"])
            c.metric("Балл приоритета", f"{row['Score']:.0f}")
            d.metric("Решение", row["Verdict"])
            st.markdown(f"### {cl.title(row['Cluster'])}")
            st.write(cl.PROFILES[row["Cluster"]])
            st.write(f"**Гипотеза:** {cl.HYPOTHESES[row['Cluster']]}")
            st.markdown(f"**Основание оценки:** {row['Reasons']}")

            left, right = st.columns(2)
            with left:
                st.plotly_chart(distance_chart(row))
                st.caption(f"Разность расстояний до второго и ближайшего медоидов: {row['margin']:.3f}. Уверенность "
                           f"считается высокой, если разность не меньше медианы по обучающей выборке "
                           f"({model.params['margin_quantiles']['q50']:.3f}), и низкой, если она меньше 10-го процентиля "
                           f"({model.params['margin_quantiles']['q10']:.3f}).")
            with right:
                med = model.cluster_medians().loc[row["Cluster"]]
                comp = pd.DataFrame(
                    {
                        "Показатель": ["kh, мД·ft", "φh, ft", "Эфф. толщина, ft", "Проницаемость, мД", "Пористость, %", "Глубина, ft"],
                        "Объект": [fmt(row["kh"]), fmt(row["phih"], 1), fmt(row["net_pay"]), fmt(row["Permeability"], 1),
                                   fmt(row["Porosity"], 1), fmt(row["Depth"])],
                        f"Медиана {row['Cluster']}": [fmt(med["kh"]), fmt(med["phih"], 1), fmt(med["net_pay"]),
                                                      fmt(med["Permeability"], 1), fmt(med["Porosity"], 1), fmt(med["Depth"])],
                    }
                )
                st.dataframe(comp, hide_index=True)

            st.subheader("Работы ГРР")
            works_block(raw.iloc[0], row, row["Verdict"])
            st.subheader("Пять ближайших объектов обучающей выборки")
            st.dataframe(model.analogs(raw.iloc[0]), hide_index=True)

# ================================================================ вкладка: кластеры и метод
with tab_about:
    st.subheader("Три типа объектов")
    med = model.cluster_medians()
    counts = model.ref["Cluster"].value_counts()
    for c in CLUSTER_NAMES:
        st.markdown(f"**{cl.title(c)}**: {counts[c]} объектов обучающей выборки, приоритет типа "
                    f"{model.params['cluster_priority'][c]:.0f} из 100")
        st.write(cl.PROFILES[c] + " " + cl.HYPOTHESES[c])
    st.dataframe(
        med.rename(columns={"Depth": "Глубина, ft", "net_pay": "Эфф. толщина, ft", "NTG": "NTG", "Porosity": "Пористость, %",
                            "Permeability": "Проницаемость, мД", "kh": "kh, мД·ft", "phih": "φh, ft"}).round(2)
    )
    st.subheader("Методика")
    st.markdown(
        """
1. **Подготовка данных.** Объекты с физически невозможными значениями относятся к группе *Invalid data*,
   объекты с флюидом вне области кейса (битум, газогидраты, CO₂) — к группе *Other*. Кластер таким объектам
   не присваивается.
2. **Признаки.** Используется девять признаков: глубина, логарифм эффективной толщины, доля коллектора (NTG),
   пористость, логарифм проницаемости, логарифм возраста, группа пород, компоненты тектонического режима
   и структурной обстановки.
3. **Отнесение к типу.** Объект относится к кластеру ближайшего медоида по расстоянию Гауэра
   (K-Medoids, алгоритм PAM, k = 3). Уверенность оценивается разностью расстояний до двух ближайших медоидов.
4. **Балл приоритета.** Балл от 0 до 100 вычисляется как взвешенное среднее процентилей пяти факторов:
   приоритета типа, kh, φh, глубины (бо́льшая глубина снижает балл) и уверенности отнесения.
   Решение: 60 баллов и выше — приоритет, от 40 до 60 — резерв, ниже 40, а также при kh в нижних 10 %
   выборки — объект невыгоден на текущих данных.
5. **Работы ГРР.** Перечень состоит из типового набора работ кластера и работ, следующих из признаков
   объекта; наборы и правила хранятся в файле `config/works.yaml`.
"""
    )
    st.subheader("Ограничения")
    st.markdown(
        """
Выводы о затратах и доходах, балл приоритета и перечни работ являются гипотезами: в данных нет экономических
показателей, свойств флюидов и сведений о расположении объектов. Кластеры частично перекрываются
(коэффициент силуэта 0,216), поэтому для объектов вблизи границ применимы гипотезы соседних кластеров.
Балл приоритета относителен, веса факторов и пороги решений заданы условно.
"""
    )
