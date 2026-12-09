"""랜덤 포레스트 | 담당: 예준
실행: python models/rf.py --no-tune → (튜닝) → 수정 후 --tag v2 --note "변경 내용"
"""
# ── 고정 ──
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.ensemble import RandomForestClassifier
from common import config as C
from common.train import cli

# ── 수정 영역: NAME, DROP, BASE, space, make_model ──
NAME = "rf"
DROP = []  # 제외할 변수 (변수 선택 실험, 예: ["tx_cnt"])
BASE = {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 20, "max_features": "sqrt",
        "max_samples": 0.3, "class_weight": None}


def space(t):
    return {"n_estimators": t.suggest_int("n_estimators", 200, 600, step=100),
            "max_depth": t.suggest_int("max_depth", 8, 30),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 200, log=True),
            "max_features": t.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
            "max_samples": t.suggest_float("max_samples", 0.1, 0.5),
            "class_weight": t.suggest_categorical("class_weight", [None, "balanced_subsample"])}


def make_model(p):
    return RandomForestClassifier(**p, random_state=C.RANDOM_STATE, n_jobs=C.N_JOBS)


# ── 고정 ──
if __name__ == "__main__":
    cli(NAME, make_model, BASE, space, DROP)
