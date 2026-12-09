"""결과 요약 → results/{데이터}/SUMMARY.md (compare·final 실행 시 자동 갱신, 예준만 커밋)
실행: python analysis/summary.py --data sample_set.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import pandas as pd
from common import config as C


def main():
    R, out = C.RESULTS, [f"# 결과 요약 — {C.FEATURE_FILE.name}\n"]

    if (R / "0_data_check.csv").exists():
        t = pd.read_csv(R / "0_data_check.csv", index_col=0)
        flag = t[t["flag"].notna()]
        out += ["## 0. 데이터 점검", f"변수 {len(t)}개 | 확인 필요 {len(flag)}개\n",
                flag[["flag", "auc", "churn_if_zero", "na", "zero"]].round(3).to_markdown() if len(flag) else "특이사항 없음", ""]

    if (R / "2_compare_candidates.csv").exists():
        c = pd.read_csv(R / "2_compare_candidates.csv")
        n_all = len(pd.read_csv(R / "2_compare_all.csv"))
        cols = ["model", "oof_pr_auc", "oof_pr_auc_fold_std", "oof_precision", "oof_log_loss", "gap", "tie"]
        out += ["## 1~2. 실험·비교 (OOF 기준)", f"전체 실험 {n_all}개 → 모델별 후보 {len(c)}개 (`2_compare_all.csv`에 전체)\n",
                c[cols].round(4).to_markdown(index=False), f"\n추천: **{c['model'].iloc[0]}**"
                + (f" | 동률: {c.loc[c['tie'], 'model'].tolist()[1:]}" if c["tie"].sum() > 1 else ""), ""]

    if (C.FINAL_DIR / "final_report.json").exists():
        r = json.loads((C.FINAL_DIR / "final_report.json").read_text(encoding="utf-8"))
        s = pd.DataFrame({"OOF": r["oof"], "TEST": r["test"]}).T.reindex(columns=C.METRICS + ["threshold"])
        out += ["## 3. 최종 모델", f"**{r['model']}** | 혼동행렬 {r['confusion']}\n", s.round(4).to_markdown(), ""]

    tops = sorted(C.FIG_DIR.glob("shap_top10_*.csv"))
    if tops:
        out += ["## 4. SHAP TOP 10"]
        for f in tops:
            out += [f"**{f.stem.replace('shap_top10_', '')}**\n", pd.read_csv(f, index_col=0).round(4).to_markdown(), ""]

    errs = sorted(C.ERR_DIR.glob("errors_*.csv"))
    errs = [f for f in errs if not f.stem.startswith("errors_group_")]
    if errs:
        out += ["## 5. 오분류 (FN vs TP 차이 큰 변수 TOP 5)"]
        for f in errs:
            t = pd.read_csv(f, index_col=0).head(5)
            out += [f"**{f.stem.replace('errors_', '')}**\n", t[["TP", "FN", "fn_vs_tp_auc"]].round(3).to_markdown(), ""]

    (R / "SUMMARY.md").write_text("\n".join(out), encoding="utf-8")
    print(f"요약: {R / 'SUMMARY.md'}")


if __name__ == "__main__":
    C.parse(C.parser())
    main()
