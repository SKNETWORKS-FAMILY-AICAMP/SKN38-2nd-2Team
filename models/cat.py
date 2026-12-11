"""CatBoost | 담당: 지훈
실행: python models/cat.py --no-tune → (튜닝) → 수정 후 --tag v2 --note "변경 내용"
"""
# ── 고정 ──
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catboost import CatBoostClassifier
from common import config as C
from common.train import cli

# ── 수정 영역: NAME, DROP, BASE, space, make_model ──
NAME = "catboost"
DROP = []  # 제외할 변수 (변수 선택 실험, 예: ["tx_cnt"])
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


def make_model(p):
    return CatBoostClassifier(
        **p,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=C.RANDOM_STATE,
        thread_count=C.N_JOBS,
        verbose=0,
    )


# ── 고정 ──
if __name__ == "__main__":
    cli(NAME, make_model, BASE, space, DROP)