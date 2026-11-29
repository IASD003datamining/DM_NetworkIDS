import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.constants import ATTACK_CATEGORY, FEATURE_COLUMNS  # noqa: E402


def make_synthetic(n=600, seed=0) -> pd.DataFrame:
    """Records whose distributions mimic NSL-KDD (normal vs SYN-flood-like attacks)."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(["normal", "neptune", "satan", "guess_passwd", "buffer_overflow"],
                        size=n, p=[.5, .3, .1, .06, .04])
    df = pd.DataFrame(0.0, index=range(n), columns=FEATURE_COLUMNS)
    df["protocol_type"] = rng.choice(["tcp", "udp", "icmp"], n, p=[.8, .15, .05])
    df["service"] = rng.choice(["http", "private", "ftp_data", "smtp", "other"], n)
    df["flag"] = rng.choice(["SF", "S0", "REJ"], n)
    attack = labels != "normal"
    df["src_bytes"] = np.where(attack, rng.integers(0, 50, n), rng.integers(100, 5000, n))
    df["dst_bytes"] = np.where(attack, 0, rng.integers(100, 10000, n))
    df["duration"] = rng.integers(0, 100, n)
    df["count"] = np.where(attack, rng.integers(100, 500, n), rng.integers(1, 20, n))
    df["srv_count"] = rng.integers(1, 50, n)
    df["serror_rate"] = np.where(attack, rng.uniform(.7, 1, n), rng.uniform(0, .1, n)).round(2)
    df["same_srv_rate"] = np.where(attack, rng.uniform(0, .2, n), rng.uniform(.8, 1, n)).round(2)
    df["logged_in"] = (~attack).astype(int)
    df["dst_host_count"] = rng.integers(1, 255, n)
    df["dst_host_srv_count"] = rng.integers(1, 255, n)
    df["label"] = labels
    df["difficulty"] = rng.integers(1, 22, n)
    df["binary"] = attack.astype(int)
    df["category"] = df["label"].map(ATTACK_CATEGORY)
    for c in FEATURE_COLUMNS:
        if c not in ("protocol_type", "service", "flag"):
            df[c] = pd.to_numeric(df[c])
    return df


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic()


@pytest.fixture(scope="session")
def raw_file(tmp_path_factory, synthetic_df):
    """A headerless file in the official NSL-KDD format."""
    path = tmp_path_factory.mktemp("data") / "KDDTrain+.txt"
    synthetic_df[FEATURE_COLUMNS + ["label", "difficulty"]].to_csv(path, header=False, index=False)
    return path
