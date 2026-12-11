"""LightGBM | 담당: 지훈
실행: python models/lgbm.py --no-tune → (튜닝) → 수정 후 --tag v2 --note "변경 내용"
"""
# ── 고정 ──
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lightgbm import LGBMClassifier
from common import config as C
from common.train import cli

# ── 수정 영역: NAME, DROP, BASE, space, make_model ──
NAME = "lgbm"
DROP = []  # 제외할 변수 (변수 선택 실험, 예: ["tx_cnt"])
BASE = {'n_estimators': 500,
        'colsample_bytree': 0.9406667293898398,
        'learning_rate': 0.021435771302094942,
        'max_depth': -1,
        'min_child_samples': 13,
        'num_leaves': 25,
        'subsample': 0.8608105305494824,
        'reg_lambda': 0.006691095492571489,
        }


def space(t):
    return {"n_estimators": t.suggest_int("n_estimators", 200, 1500, step=100),
            "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": t.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": t.suggest_int("min_child_samples", 10, 500, log=True),
            "subsample": t.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "scale_pos_weight": t.suggest_float("scale_pos_weight", 1, 10)}


def make_model(p):
    return LGBMClassifier(**p, subsample_freq=1, random_state=C.RANDOM_STATE, n_jobs=C.N_JOBS, verbose=-1)


# ── 고정 ──
if __name__ == "__main__":
    cli(NAME, make_model, BASE, space, DROP)
