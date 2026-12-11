"""CatBoost — 범주 변수(city, registered_via)는 CatBoost 범주 처리"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catboost import CatBoostClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from common import config as C
from common.data import cats_to_int
from common.train import cli

NAME = "catboost"
DROP = []
BASE = {'iterations': 600,
        'depth': 6,
        'l2_leaf_reg': 1.0324910408789012,
        'learning_rate': 0.020065613395336104,
        }


def space(t):
    return {
        "iterations": t.suggest_int("iterations", 300, 1500, step=100),
        "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "depth": t.suggest_int("depth", 4, 8),
        "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
    }


CAT = tuple(c for c in ("city", "registered_via") if c not in DROP)


def make_model(p):
    return make_pipeline(FunctionTransformer(cats_to_int), CatBoostClassifier(
        **p,
        cat_features=CAT,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=C.RANDOM_STATE,
        thread_count=C.N_JOBS,
        verbose=0,
        allow_writing_files=False,
    ))


if __name__ == "__main__":
    cli(NAME, make_model, BASE, space, DROP)
