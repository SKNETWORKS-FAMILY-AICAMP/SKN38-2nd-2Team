"""최종 모델 불러오기·예측 (앱·외부 공용)
load()            results/{데이터}/3_final/final_model.json + _models/*.pkl (데이터: 환경변수 KKBOX_DATA)
predict(X, final) → churn_proba, churn_pred (임계값 적용)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import joblib
import pandas as pd
from common import config as C


def load(path=None):
    final = json.loads((path or C.FINAL_DIR / "final_model.json").read_text(encoding="utf-8"))
    final["models"] = {n: joblib.load(C.MODEL_DIR / f"{n}.pkl") for n in final["components"]}
    return final


def predict(X, final):
    p = sum(w * final["models"][n].predict_proba(X.reindex(columns=final["columns"][n]))[:, 1]
            for n, w in final["components"].items())
    return pd.DataFrame({"churn_proba": p, "churn_pred": (p >= final["threshold"]).astype(int)}, index=X.index)
