"""Модель кластеризации объектов МСБ.

Модуль реализует этапы, описанные в исследовательском ноутбуке:
1. проверка данных и разделение объектов на группы Model, Invalid data и Other;
2. построение девяти признаков модели из исходной таблицы;
3. расчёт расстояния Гауэра между объектами;
4. кластеризация методом K-Medoids (алгоритм PAM);
5. отнесение нового объекта к ближайшему медоиду, оценка уверенности и подбор аналогов.

Совпадение меток с ноутбуком на обучающей и тестовой выборках проверяется в tests/test_model.py.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import dictionaries as dic

# Признаки, которые участвуют в расстоянии
NUMERIC = ["Depth", "log_net_pay", "NTG", "Porosity", "log_perm", "log_age"]
CATEGORICAL = ["Lithology group"]
SETS = ["Tectonic", "Structure"]  # составные значения, сравниваются как множества
K = 3
CLUSTER_NAMES = ["C1", "C2", "C3"]

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


# ------------------------------------------------------------------ 1. проверка данных
def check_columns(df):
    missing = [c for c in dic.RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("В данных нет столбцов: " + ", ".join(missing))


def data_group(df):
    """Делит строки на три группы и объясняет причину.

    Invalid data - физически невозможные или пустые числовые значения;
    Other - флюид вне области кейса;
    Model - всё остальное, такие объекты кластеризуются.
    Возвращает две серии: группу и причину.
    """
    check_columns(df)
    num = df[dic.RAW_NUMERIC].apply(pd.to_numeric, errors="coerce")
    gross = num["Thickness (gross average ft)"]
    net = num["Thickness (net pay average ft)"]

    checks = [
        (num.isna().any(axis=1), "не заполнены или не числа: числовые параметры"),
        (net > gross, "эффективная толщина больше общей"),
        (net <= 0, "эффективная толщина не больше 0"),
        (gross <= 0, "общая толщина не больше 0"),
        ((num["Porosity"] <= 0) | (num["Porosity"] >= 100), "пористость вне диапазона 0–100 %"),
        (num["Permeability"] <= 0, "проницаемость не больше 0"),
        (num["Depth"] <= 0, "глубина не больше 0"),
    ]
    reasons = pd.Series("", index=df.index)
    for failed, text in checks:
        for idx in df.index[failed.fillna(False)]:
            reasons[idx] = text if reasons[idx] == "" else reasons[idx] + "; " + text

    group = pd.Series("Model", index=df.index)
    group[reasons != ""] = "Invalid data"

    fluid = df["Hydrocarbon type"].map(dic.norm)
    other = (group == "Model") & ~fluid.isin(dic.IN_SCOPE_FLUIDS)
    group[other] = "Other"
    reasons[other] = "тип флюида вне области кейса: " + fluid[other].replace("", "не указан")
    return group, reasons


# ------------------------------------------------------------------ 2. признаки
def prepare(df):
    """Признаки модели и описательные столбцы. Один и тот же код для train и новых объектов."""
    num = df[dic.RAW_NUMERIC].apply(pd.to_numeric, errors="coerce")
    # у невозможных значений (0 или меньше) логарифма нет; такие строки всё равно не кластеризуются
    num = num.where(num > 0)
    net = num["Thickness (net pay average ft)"]

    out = pd.DataFrame(index=df.index)
    # числовые признаки: толщину и проницаемость логарифмируем, они меняются на порядки
    out["Depth"] = num["Depth"]
    out["log_net_pay"] = np.log10(net)
    out["NTG"] = net / num["Thickness (gross average ft)"]  # доля коллектора в разрезе
    out["Porosity"] = num["Porosity"]
    out["log_perm"] = np.log10(num["Permeability"])
    out["log_age"] = np.log10(df["Reservoir period"].map(dic.reservoir_age))
    out["age_weight"] = df["Reservoir period"].map(dic.unit_weight)  # точность записи периода
    # категориальные признаки
    out["Lithology group"] = df["Lithology"].map(dic.lithology_group)
    out["Tectonic"] = df["Tectonic regime"].map(dic.tokens)
    out["Structure"] = df["Structural setting"].map(dic.tokens)

    # дальше - только для описания и ранжирования, в расстоянии не участвует
    out["Fluid"] = df["Hydrocarbon type"].map(dic.norm)
    out["Stage"] = df["Reservoir status"].map(dic.stage)
    out["Status"] = df["Reservoir status"].map(dic.status)
    out["Stage group"] = df["Reservoir status"].map(dic.stage_group)
    out["Era"] = df["Reservoir period"].map(dic.era)
    out["net_pay"] = net
    out["Permeability"] = num["Permeability"]
    out["kh"] = num["Permeability"] * net  # проводимость, мД·ft: от неё зависит дебит
    out["phih"] = num["Porosity"] / 100 * net  # ёмкость, ft: запасы на единицу площади
    return out


def multi_hot(sets, vocab):
    """Таблица 0/1: есть ли каждый компонент словаря в значении объекта."""
    rows = [[1.0 if token in s else 0.0 for token in vocab] for s in sets]
    return np.array(rows).reshape(len(rows), len(vocab))


# ------------------------------------------------------------------ 4. PAM
def pam(D, k, max_iter=100):
    """K-Medoids, алгоритм PAM. На входе матрица расстояний, на выходе номера медоидов.

    BUILD: первый медоид - объект с наименьшей суммой расстояний до всех,
    следующие выбираются так, чтобы сильнее всего уменьшить эту сумму.
    SWAP: пока выгодно, меняем один медоид на другой объект.
    """
    medoids = [int(np.argmin(D.sum(axis=1)))]
    while len(medoids) < k:
        gain = np.maximum(D[:, medoids].min(axis=1)[:, None] - D, 0).sum(axis=0)
        gain[medoids] = -1
        medoids.append(int(np.argmax(gain)))

    cost = D[:, medoids].min(axis=1).sum()
    for _ in range(max_iter):
        best_delta, best_swap = 0.0, None
        for i in range(k):
            others = medoids[:i] + medoids[i + 1 :]
            new_cost = np.minimum(D[:, others].min(axis=1)[:, None], D).sum(axis=0)
            new_cost[medoids] = np.inf
            j = int(np.argmin(new_cost))
            if new_cost[j] - cost < best_delta - 1e-12:
                best_delta, best_swap = new_cost[j] - cost, (i, j)
        if best_swap is None:
            break
        medoids[best_swap[0]] = best_swap[1]
        cost += best_delta
    return np.array(medoids)


# ------------------------------------------------------------------ модель целиком
class ClusterModel:
    """Сохранённые параметры + объекты train (группа Model).

    Объекты train нужны для трёх вещей: медоиды, аналоги и процентили в ранжировании.
    """

    def __init__(self, params, reference_raw):
        self.params = params
        self.mean = pd.Series(params["mean"])
        self.scale = pd.Series(params["scale"])
        self.ranges = params["ranges"]
        self.vocab = params["vocab"]

        self.reference_raw = reference_raw
        self.ref = prepare(reference_raw)
        self.ref_z = self._standardize(self.ref)
        self.ref["Cluster"] = reference_raw["Cluster"].to_numpy()

        self.medoid_ids = params["medoid_row_ids"]
        self.medoid_z = self.ref_z.loc[self.medoid_ids]

        # отрыв от второго медоида у объектов train: по нему считается уверенность
        d = np.sort(self.distances(self.ref_z, self.medoid_z), axis=1)
        self.ref["margin"] = d[:, 1] - d[:, 0]

    # --- обучение -------------------------------------------------------
    @classmethod
    def fit(cls, train_raw):
        """Обучение на исходной таблице train."""
        group, _ = data_group(train_raw)
        model_rows = train_raw[group == "Model"].copy()
        feat = prepare(model_rows)

        # стандартизация числовых признаков (как StandardScaler)
        mean = feat[NUMERIC].mean()
        scale = feat[NUMERIC].std(ddof=0)
        z = feat.copy()
        z[NUMERIC] = (feat[NUMERIC] - mean) / scale

        params = {
            "mean": mean.to_dict(),
            "scale": scale.to_dict(),
            "ranges": (z[NUMERIC].max() - z[NUMERIC].min()).to_dict(),  # размахи для расстояния Гауэра
            "vocab": {c: sorted(set().union(*feat[c])) for c in SETS},  # компоненты тектоники и структуры
            "known_values": {  # значения из train: новые значения вызывают предупреждение
                c: sorted(model_rows[c].map(dic.norm).unique().tolist())
                for c in ["Lithology", "Reservoir period", "Reservoir status"]
            },
        }

        # матрица расстояний нужна до создания модели, поэтому считаем её на временном объекте
        tmp = cls.__new__(cls)
        tmp.ranges, tmp.vocab = params["ranges"], params["vocab"]
        D = tmp.distances(z, z)
        medoids = pam(D, K)
        labels = np.argmin(D[:, medoids], axis=1)

        params["medoid_row_ids"] = [int(i) for i in feat.index[medoids]]
        reference = model_rows.copy()
        reference["Cluster"] = [CLUSTER_NAMES[c] for c in labels]

        model = cls(params, reference)
        model.params["cluster_priority"] = model._cluster_priority()
        model.params["margin_quantiles"] = {
            "q10": float(model.ref["margin"].quantile(0.10)),
            "q50": float(model.ref["margin"].quantile(0.50)),
        }
        return model

    def _cluster_priority(self):
        """Приоритет кластера: средний процентиль kh и φh объектов кластера, 0–100."""
        kh = self.percentile("kh", self.ref["kh"])
        phih = self.percentile("phih", self.ref["phih"])
        pct = (kh + phih) / 2
        return {c: float(pct[self.ref["Cluster"] == c].mean()) for c in CLUSTER_NAMES}

    # --- сохранение и загрузка -----------------------------------------
    def save(self, folder=MODEL_DIR):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.params, ensure_ascii=False, indent=2)
        (folder / "params.json").write_text(text, encoding="utf-8")
        self.reference_raw.to_csv(folder / "reference.csv")

    @classmethod
    def load(cls, folder=MODEL_DIR):
        folder = Path(folder)
        params = json.loads((folder / "params.json").read_text(encoding="utf-8"))
        reference = pd.read_csv(folder / "reference.csv", index_col=0)
        return cls(params, reference)

    # --- 3. расстояние Гауэра ------------------------------------------
    def _standardize(self, feat):
        z = feat.copy()
        z[NUMERIC] = (feat[NUMERIC] - self.mean[NUMERIC]) / self.scale[NUMERIC]
        # период не распознан: возраст просто не участвует в расстоянии (вес 0)
        unknown_age = z["log_age"].isna()
        z.loc[unknown_age, "log_age"] = 0.0
        z.loc[unknown_age, "age_weight"] = 0.0
        return z

    def distances(self, A, B):
        """Расстояние Гауэра между объектами A (строки) и B (столбцы), от 0 до 1.

        Для каждого признака считаем расстояние от 0 до 1 и берём среднее:
        - числовой признак: |a - b| / размах признака в train;
        - группа пород: 0, если совпадает, иначе 1;
        - тектоника и структура: расстояние Жаккара между множествами компонентов;
        - возраст: с весом точности записи периода у обоих объектов.
        """
        parts = {}
        for c in NUMERIC:
            a = A[c].to_numpy(dtype=float)
            b = B[c].to_numpy(dtype=float)
            parts[c] = np.minimum(np.abs(a[:, None] - b[None, :]) / self.ranges[c], 1.0)
        for c in CATEGORICAL:
            a = A[c].to_numpy(dtype=object)
            b = B[c].to_numpy(dtype=object)
            parts[c] = (a[:, None] != b[None, :]).astype(float)
        for c in SETS:
            ma = multi_hot(A[c], self.vocab[c])
            mb = multi_hot(B[c], self.vocab[c])
            common = ma @ mb.T
            union = ma.sum(axis=1)[:, None] + mb.sum(axis=1)[None, :] - common
            parts[c] = np.where(union > 0, 1 - common / np.maximum(union, 1), 1.0)

        w = np.outer(A["age_weight"].to_numpy(dtype=float), B["age_weight"].to_numpy(dtype=float))
        without_age = sum(p for c, p in parts.items() if c != "log_age")
        return (without_age + w * parts["log_age"]) / (len(parts) - 1 + w)

    # --- 5. новые объекты ------------------------------------------------
    def warnings(self, raw):
        """Значения, которых не было в train. Объект всё равно считается, но пользователь видит предупреждение."""
        known = self.params["known_values"]
        result = []
        for _, row in raw.iterrows():
            notes = []
            group = dic.lithology_group(row["Lithology"])
            if group == "Unclassified":
                notes.append(f"литология «{row['Lithology']}» не входит в справочник групп пород")
            elif dic.norm(row["Lithology"]) not in known["Lithology"]:
                notes.append(f"новая литология «{row['Lithology']}», группа {group}")

            if not dic.period_units(row["Reservoir period"]):
                notes.append(f"период «{row['Reservoir period']}» не распознан, возраст не учитывается")
            elif dic.norm(row["Reservoir period"]) not in known["Reservoir period"]:
                notes.append(f"новая запись периода «{row['Reservoir period']}»")

            for col, key in [("Tectonic regime", "Tectonic"), ("Structural setting", "Structure")]:
                new = [t for t in dic.tokens(row[col]) if t not in self.vocab[key]]
                if new:
                    notes.append(f"{col}: новые значения {', '.join(new)} не учитываются в расстоянии")

            if dic.stage(row["Reservoir status"]) == "Unclassified":
                notes.append(f"статус «{row['Reservoir status']}» не распознан")
            result.append(notes)
        return pd.Series(result, index=raw.index, dtype=object)

    def confidence(self, margin):
        """Уверенность по отрыву от второго медоида: сравниваем с объектами train."""
        q = self.params["margin_quantiles"]
        return np.where(margin >= q["q50"], "высокая", np.where(margin >= q["q10"], "средняя", "низкая"))

    def predict(self, raw):
        """Результат по каждому объекту: группа, причина, кластер, расстояния до медоидов,
        уверенность, kh, φh и предупреждения."""
        check_columns(raw)
        group, reason = data_group(raw)
        out = pd.DataFrame({"Group": group, "Reason": reason}, index=raw.index)

        feat = prepare(raw)
        for col in ["Fluid", "Stage", "Status", "Stage group", "Era", "Lithology group", "Depth", "NTG", "Porosity",
                    "Permeability", "net_pay", "kh", "phih"]:
            out[col] = feat[col]

        # объектам вне группы Model кластер не присваивается, вместо него пишем группу
        out["Cluster"] = out["Group"].where(out["Group"] != "Model")
        for c in CLUSTER_NAMES:
            out[f"d_{c}"] = np.nan
        out["margin"] = np.nan
        out["Confidence"] = ""

        ok = out.index[out["Group"] == "Model"]
        if len(ok):
            d = self.distances(self._standardize(feat.loc[ok]), self.medoid_z)
            nearest = np.argmin(d, axis=1)
            d_sorted = np.sort(d, axis=1)
            margin = d_sorted[:, 1] - d_sorted[:, 0]
            out.loc[ok, "Cluster"] = [CLUSTER_NAMES[i] for i in nearest]
            for i, c in enumerate(CLUSTER_NAMES):
                out.loc[ok, f"d_{c}"] = d[:, i]
            out.loc[ok, "margin"] = margin
            out.loc[ok, "Confidence"] = self.confidence(margin)

        out["Warnings"] = self.warnings(raw)
        return out

    def analogs(self, raw_row, n=5):
        """n ближайших к объекту объектов train."""
        if isinstance(raw_row, pd.Series):
            frame = raw_row.to_frame().T
        else:
            frame = raw_row.iloc[[0]]
        d = self.distances(self._standardize(prepare(frame)), self.ref_z)[0]
        order = np.argsort(d)[:n]
        ref = self.reference_raw.iloc[order]
        return pd.DataFrame(
            {
                "row_id": ref.index,
                "Кластер": ref["Cluster"].to_numpy(),
                "Расстояние": d[order].round(3),
                "Флюид": ref["Hydrocarbon type"].to_numpy(),
                "Литология": ref["Lithology"].to_numpy(),
                "Тектоника": ref["Tectonic regime"].to_numpy(),
                "Период": ref["Reservoir period"].to_numpy(),
                "Глубина, ft": ref["Depth"].to_numpy(),
                "Эфф. толщина, ft": ref["Thickness (net pay average ft)"].to_numpy(),
                "Проницаемость, мД": ref["Permeability"].to_numpy(),
                "kh, мД·ft": self.ref["kh"].iloc[order].round(0).to_numpy(),
            }
        )

    # --- статистика по train ---------------------------------------------
    def percentile(self, column, values):
        """Какая доля объектов train (в %) имеет значение не больше данного. Одинаковые значения делятся пополам."""
        ref = np.sort(self.ref[column].to_numpy(dtype=float))
        v = np.asarray(values, dtype=float)
        below = np.searchsorted(ref, v, side="left")
        below_or_equal = np.searchsorted(ref, v, side="right")
        pct = 100 * (below + below_or_equal) / 2 / len(ref)
        return pd.Series(pct, index=getattr(values, "index", None))

    def margin_percentile(self, values):
        return self.percentile("margin", values)

    def cluster_medians(self):
        cols = ["Depth", "net_pay", "NTG", "Porosity", "Permeability", "kh", "phih"]
        return self.ref.groupby("Cluster")[cols].median().reindex(CLUSTER_NAMES)
