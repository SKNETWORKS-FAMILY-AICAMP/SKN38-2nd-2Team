"""모델 비교·후보 선정·앙상블 | 담당: 예준
실험표  : results/{데이터}/1_scores/*.json 전체 (OOF 기준, test 비공개) — 팀원 json이 모이면 자동 포함
후보    : family별 OOF PR-AUC 최고 1개
추천    : 후보 1등 / 1등과 차이 ≤ 1등 fold 표준편차 → 동률 (log_loss·속도·해석으로 판단)
앙상블  : 후보 상위 2개 OOF 가중평균, 단독 대비 PR-AUC +0.01 이상 시 ens_* 후보로 추가 (_preds 필요)
출력    : results/{데이터}/2_compare_all.csv, 2_compare_candidates.csv·md, SUMMARY.md
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from common import config as C
from common.data import load_data
from common.train import load_preds, save
from analysis import summary

COLS = ["model", "family", "oof_log_loss", "oof_pr_auc", "oof_pr_auc_fold_std", "oof_recall", "oof_precision", "oof_f1",
        "oof_roc_auc", "oof_accuracy", "tune_metric", "base_cv", "tune_cv", "fit_sec", "note"]


def load_scores(dry=False):
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in C.SCORE_DIR.glob("*.json")]
    rows = [{**s, **{f"{k}_{m}": v for k in ("oof", "test") for m, v in s[k].items()}}
            for s in rows if s["model"].endswith("_dry") == dry]
    return pd.DataFrame(rows).sort_values("oof_pr_auc", ascending=False).reset_index(drop=True)


def candidates(df):
    cand = df.loc[df.groupby("family")["oof_pr_auc"].idxmax()].sort_values("oof_pr_auc", ascending=False)
    best = cand.iloc[0]
    cand["gap"] = best["oof_pr_auc"] - cand["oof_pr_auc"]
    cand["tie"] = cand["gap"] <= best["oof_pr_auc_fold_std"]
    return cand.reset_index(drop=True)


def ensemble(cand, dry=False, min_gain=0.01):
    single = cand[cand["family"] != "ens"]
    if len(single) < 2:
        return None
    a, b = single["model"].iloc[:2]
    miss = [f"{n}_{k}" for n in (a, b) for k in ("oof", "test") if not (C.PRED_DIR / f"{n}_{k}.parquet").exists()]
    if miss:
        print(f"\n[앙상블] 생략: _preds 없음 {miss} (드라이브에서 받기)")
        return None
    _, _, y_tr, y_te = load_data(dry, verbose=False)
    oa, ob = load_preds(a).loc[y_tr.index], load_preds(b).loc[y_tr.index]
    res = pd.Series({w: average_precision_score(y_tr, w * oa + (1 - w) * ob) for w in np.round(np.arange(1, -0.01, -0.1), 1)})
    w, gain = res.idxmax(), res.max() - max(res[1.0], res[0.0])
    print(f"\n[앙상블] {a} 비중별 OOF PR-AUC: " + ", ".join(f"{k}:{v:.4f}" for k, v in res.items()))
    if gain < min_gain:
        print(f"[앙상블] 미채택 (최고 {w}, +{gain:.4f} < {min_gain})")
        return None
    ta, tb = load_preds(a, "test").loc[y_te.index], load_preds(b, "test").loc[y_te.index]
    return save(f"ens_{a}_{b}".replace("_dry", ""), y_tr, (w * oa + (1 - w) * ob).values, y_te, (w * ta + (1 - w) * tb).values,
                {a: w, b: round(1 - w, 1)}, dry=dry, family="ens", tag=f"{a}+{b}", note=f"{a} {w} + {b} {1 - w:.1f}")


def main(dry=False):
    for f in C.SCORE_DIR.glob("ens_*.json"):
        f.unlink()  # 앙상블은 매번 다시 계산
    df = load_scores(dry)
    if df["features"].nunique() > 1:
        print(f"[주의] 데이터 버전이 다른 실험 섞임: {df['features'].unique().tolist()}")
    ensemble(candidates(df), dry)
    df = load_scores(dry)
    cand = candidates(df)
    sfx = "_dry" if dry else ""
    df.reindex(columns=COLS).to_csv(C.RESULTS / f"2_compare_all{sfx}.csv", index=False)
    cand.reindex(columns=COLS + ["gap", "tie"]).to_csv(C.RESULTS / f"2_compare_candidates{sfx}.csv", index=False)
    (C.RESULTS / f"2_compare_candidates{sfx}.md").write_text(
        cand.reindex(columns=COLS[:10] + ["gap", "tie"]).to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")

    show = ["model", "oof_log_loss", "oof_pr_auc", "oof_pr_auc_fold_std", "oof_precision", "fit_sec", "note"]
    print(f"\n[전체 실험 {len(df)}개]\n" + df.reindex(columns=show).round(4).to_string(index=False))
    print(f"\n[후보: family별 1개]\n" + cand.reindex(columns=show[:-1] + ["gap", "tie"]).round(4).to_string(index=False))
    ties = cand.loc[cand["tie"], "model"].tolist()
    print(f"\n추천: {ties[0]}" + (f" | 동률: {ties[1:]} → log_loss·속도·해석으로 결정" if len(ties) > 1 else ""))
    if not dry:
        summary.main()
    return df, cand


if __name__ == "__main__":
    main(C.parse(C.parser()).dry)
