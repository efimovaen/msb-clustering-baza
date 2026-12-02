"""Обучает модель на data/train.csv и сохраняет параметры в папку model/.

Запуск из корня репозитория:  python scripts/train_model.py
Нужен, только если поменялись данные train: приложение само модель не обучает.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from msb.model import ClusterModel  # noqa: E402


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv", index_col="row_id")
    model = ClusterModel.fit(train)
    model.save(ROOT / "model")
    print("медоиды (row_id):", model.params["medoid_row_ids"])
    print(model.ref["Cluster"].value_counts().sort_index().to_string())
    print("приоритет типов:", {k: round(v, 1) for k, v in model.params["cluster_priority"].items()})


if __name__ == "__main__":
    main()
