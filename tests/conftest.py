import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from msb.model import ClusterModel  # noqa: E402


@pytest.fixture(scope="session")
def model():
    return ClusterModel.load(ROOT / "model")
