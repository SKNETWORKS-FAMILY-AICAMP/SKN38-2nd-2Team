"""SHAP 해석 (누구나 자기 모델로 실행)
트리 모델: TreeExplainer / 그 외(logreg 등): Permutation (표본 축소)
출력: results/{데이터}/4_figures/shap_summary_{model}.png, shap_bar_{model}.png, shap_top10_{model}.csv
실행: python analysis/shap_report.py --model lgbm_tuned
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from common import config as C
from common.data import load_data


def shap_values(model, X):
    try:
        sv = shap.TreeExplainer(model).shap_values(X)
        return (sv[..., 1] if np.ndim(sv) == 3 else sv), X  # rf: 클래스별 출력 → 이탈(1)
    except Exception:
        X = X.iloc[:500]
        f = lambda d: model.predict_proba(pd.DataFrame(d, columns=X.columns))[:, 1]
        return shap.PermutationExplainer(f, shap.maskers.Independent(X, 100))(X).values, X


def main(name="xgb_tuned", dry=False, top=10):
    name += "_dry" if dry and not name.endswith("_dry") else ""
    model = joblib.load(C.MODEL_DIR / f"{name}.pkl")
    _, X_te, _, _ = load_data(dry, verbose=False)
    X_te = X_te[json.loads((C.SCORE_DIR / f"{name}.json").read_text(encoding="utf-8"))["columns"]]  # 학습 때 쓴 변수
    sv, X = shap_values(model, X_te.sample(min(C.SHAP_SAMPLE_N, len(X_te)), random_state=C.RANDOM_STATE))

    for kind, fn in [("dot", "summary"), ("bar", "bar")]:
        shap.summary_plot(sv, X, plot_type=kind, max_display=20, show=False)
        plt.title(f"SHAP {fn} ({name}, n={len(X):,})")
        plt.tight_layout()
        plt.savefig(C.FIG_DIR / f"shap_{fn}_{name}.png", dpi=150)
        plt.close()

    S = pd.DataFrame(sv, columns=X.columns, index=X.index)
    tab = pd.DataFrame({"mean_abs_shap": S.abs().mean(),
                        "rho": S.corrwith(X, method="spearman")})  # 변수 값과 SHAP의 순위 상관
    tab["direction"] = tab["rho"].map(lambda r: "값↑ 이탈↑" if r >= 0.5 else "값↑ 이탈↓" if r <= -0.5 else "비단조 (그림 확인)")
    tab = tab.sort_values("mean_abs_shap", ascending=False).head(top)
    tab.to_csv(C.FIG_DIR / f"shap_top{top}_{name}.csv", encoding="utf-8-sig")
    print(tab.round(4).to_string())
    return tab


if __name__ == "__main__":
    ap = C.parser()
    ap.add_argument("--model", default="xgb_tuned")
    a = C.parse(ap)
    main(a.model, a.dry)
