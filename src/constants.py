"""Shared constants for the NSL-KDD Network IDS project.

Every module imports paths, column lists and the attack taxonomy from here,
so there is exactly one source of truth for the whole pipeline.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_PATH = RAW_DIR / "KDDTrain+.txt"
TEST_PATH = RAW_DIR / "KDDTest+.txt"
TRAIN_20_PATH = RAW_DIR / "KDDTrain+_20Percent.txt"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_ROOT = PROJECT_ROOT / "results"
RESULTS_DIR = RESULTS_ROOT / "models"          # tuning + evaluation outputs
PREPROCESSING_RESULTS_DIR = RESULTS_ROOT / "preprocessing"
EDA_RESULTS_DIR = RESULTS_ROOT / "eda"
STATS_RESULTS_DIR = RESULTS_ROOT / "statistique"

RANDOM_STATE = 42
CV_FOLDS = 5

# ---------------------------------------------------------------- columns
FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
ALL_COLUMNS = FEATURE_COLUMNS + ["label", "difficulty"]

CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]
BINARY_FLAG_COLUMNS = ["land", "logged_in", "root_shell", "is_host_login", "is_guest_login"]
NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]

# Heavily right-skewed volume/count features (skewness 12 to 290 in the EDA):
# log1p is applied before Z-score scaling.
LOG_COLUMNS = ["duration", "src_bytes", "dst_bytes", "hot", "num_compromised",
               "num_root", "num_file_creations", "num_access_files", "count", "srv_count"]

# Constant (always 0 in KDDTrain+): carries no information.
DROP_COLUMNS = ["num_outbound_cmds"]

TARGETS = ("binary", "category")
BINARY_CLASS_NAMES = ["normal", "attack"]
CATEGORY_ORDER = ["Normal", "DoS", "Probe", "R2L", "U2R"]

# Standard attack-category grouping (Tavallaee et al., 2009; KDD'99 task description).
ATTACK_CATEGORY = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

# Minimum size required by the course specification (raw data).
MIN_RAW_RECORDS = 10_000
MIN_ATTRIBUTES = 10
