"""로지스틱 회귀 | 담당: 기현
전처리: 숫자형 signed log → 중앙값 대치 + 결측 표시 → 표준화 / 범주형 원핫
실행: python models/logreg.py --no-tune → (튜닝) → 수정 후 --tag v2 --note "변경 내용"
"""
# ── 고정 ──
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

# ── 수정 영역: NAME, DROP, BASE, space, make_model ──
NAME = "logreg"
DROP = []  # 제외할 변수 (변수 선택 실험, 예: ["tx_cnt"])
BASE = {"C": 0.1, "penalty": "l1", "solver": "liblinear", "class_weight": None}

def space(t):
    return {
        "C": t.suggest_float("C", 0.0001, 100, log=True),
        "penalty": t.suggest_categorical("penalty", ["l1", "l2"]),
        "solver": "liblinear",
        "class_weight": t.suggest_categorical(
            "class_weight", [None, "balanced"]
        )
    }


def make_model(p):
    pre = ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(signed_log1p, feature_names_out="one-to-one"), SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                              OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)), cat_cols)])
    return make_pipeline(pre, LogisticRegression(**p, max_iter=2000))


# ── 고정 ──
if __name__ == "__main__":
    cli(NAME, make_model, BASE, space, DROP)
