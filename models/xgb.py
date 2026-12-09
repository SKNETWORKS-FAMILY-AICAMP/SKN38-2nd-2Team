"""XGBoost | 담당: 예준
실행: python models/xgb.py --no-tune → (튜닝) → 수정 후 --tag v2 --note "변경 내용"
"""
# ── 고정 ──
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xgboost import XGBClassifier
from common import config as C
from common.train import cli

# ── 수정 영역: NAME, DROP, BASE, space, make_model ──
NAME = "xgb"
DROP = []  # 제외할 변수 (변수 선택 실험, 예: ["tx_cnt"])
BASE = {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1.0,
        "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "scale_pos_weight": 1.0}


def space(t):
    return {"n_estimators": t.suggest_int("n_estimators", 200, 1500, step=100),
            "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": t.suggest_int("max_depth", 3, 10),
            "min_child_weight": t.suggest_float("min_child_weight", 1, 100, log=True),
            "subsample": t.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "scale_pos_weight": t.suggest_float("scale_pos_weight", 1, 10)}


def make_model(p):
    return XGBClassifier(**p, tree_method="hist", random_state=C.RANDOM_STATE, n_jobs=C.N_JOBS)


# ── 고정 ──
if __name__ == "__main__":
    cli(NAME, make_model, BASE, space, DROP)
