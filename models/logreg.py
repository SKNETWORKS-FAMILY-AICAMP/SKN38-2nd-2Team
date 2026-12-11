"""로지스틱 회귀 — 숫자형: signed log1p → 중앙값 대치(결측 표시) → 표준화 / 범주형: 원핫"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from common.data import cat_cols, num_cols, signed_log1p
from common.train import cli

NAME = "logreg"
DROP = []
BASE = {"C": 0.1, "penalty": "l1", "solver": "liblinear", "class_weight": None}


def space(t):
    return {"C": t.suggest_float("C", 1e-3, 10, log=True),
            "class_weight": t.suggest_categorical("class_weight", [None, "balanced"])}


def make_model(p):
    pre = ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(signed_log1p, feature_names_out="one-to-one"), SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                              OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)), cat_cols)])
    return make_pipeline(pre, LogisticRegression(**p, max_iter=2000))


if __name__ == "__main__":
    cli(NAME, make_model, BASE, space, DROP)
