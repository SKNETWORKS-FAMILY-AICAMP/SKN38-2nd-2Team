"""오분류 분석: OOF 기준 TP · FN · FP · TN 그룹별 변수 비교 → 5_errors/"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import config as C
from common.data import cat_cols, load_data
from common.train import load_preds

GROUPS = ["TP", "FN", "FP", "TN"]


def auc_between(x, is_a):
    """두 그룹을 변수 하나로 구분하는 정도 (0.5 = 차이 없음)"""
    return roc_auc_score(is_a, x.fillna(x.median())) if is_a.nunique() == 2 else np.nan


def main(name="xgb_base", dry=False, top=10):
    name += "_dry" if dry and not name.endswith("_dry") else ""
    s = json.loads((C.SCORE_DIR / f"{name}.json").read_text(encoding="utf-8"))
    X, _, y, _ = load_data(dry, verbose=False)
    X, p = X[s["columns"]], load_preds(name).loc[y.index]
    hit = p >= s["threshold"]
    g = pd.Series(np.select([(y == 1) & hit, (y == 1) & ~hit, (y == 0) & hit], GROUPS[:3], "TN"), index=y.index)

    tab = X.groupby(g).median().T.reindex(columns=GROUPS)
    churn, normal = g.isin(["TP", "FN"]), g.isin(["FP", "TN"])
    tab["fn_vs_tp_auc"] = [auc_between(X.loc[churn, c], g[churn] == "FN") for c in X]
    tab["fp_vs_tn_auc"] = [auc_between(X.loc[normal, c], g[normal] == "FP") for c in X]
    tab = tab.sort_values("fn_vs_tp_auc", key=lambda a: (a - 0.5).abs(), ascending=False)
    tab.to_csv(C.ERR_DIR / f"errors_{name}.csv", encoding="utf-8-sig")

    grp = pd.concat([pd.DataFrame({"var": c, "value": X.loc[churn, c], "fn": g[churn] == "FN"})
                     for c in cat_cols(X)])
    if len(grp):
        grp = grp.groupby(["var", "value"])["fn"].agg(churners="size", fn_rate="mean").reset_index()
        grp = grp[grp["churners"] >= 30].sort_values("fn_rate", ascending=False)  # 이탈자 30명 미만 그룹 제외
        grp.to_csv(C.ERR_DIR / f"errors_group_{name}.csv", index=False, encoding="utf-8-sig")

    print(f"[{name}] 임계값 {s['threshold']:.4f} | " + " ".join(f"{k} {(g == k).sum():,}" for k in GROUPS))
    print(f"\n놓친 이탈자(FN)가 잡힌 이탈자(TP)와 다른 변수 TOP {top}\n" + tab.head(top).round(3).to_string())
    if len(grp):
        print(f"\n놓친 비율 높은 그룹 TOP {top} (전체 {(g == 'FN').sum() / churn.sum():.3f})\n" + grp.head(top).round(3).to_string(index=False))
    return tab


if __name__ == "__main__":
    ap = C.parser()
    ap.add_argument("--model", default="xgb_base")
    a = C.parse(ap)
    main(a.model, a.dry)
