"""최종 모델 확정·test 공개 | 담당: 예준
FINAL 미지정 → compare 추천 1등
출력 (results/{데이터}/3_final/, --dry: 3_final_dry/):
  final_model.json        앱용 정의 (구성 모델·가중치·모델별 변수, 임계값)
  final_report.json       OOF·test 점수, 혼동행렬
  threshold_table_test.csv, pr_curve.png
실행: python analysis/final.py --model xgb_tuned
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_curve
from analysis.compare import candidates, load_scores
from common import config as C
from common.data import feature_version, load_data
from common.evaluate import fmt, threshold_table
from common.train import load_preds
from analysis import summary

FINAL = None  # 예: "xgb_tuned", "ens_xgb_tuned_lgbm_tuned"


def main(name=FINAL, dry=False):
    out = C.RESULTS / "3_final_dry" if dry else C.FINAL_DIR
    out.mkdir(exist_ok=True)
    df = load_scores(dry)
    name = name or candidates(df)["model"].iloc[0]
    name += "_dry" if dry and not name.endswith("_dry") else ""
    s = df.set_index("model").loc[name]
    _, _, _, y_te = load_data(dry, verbose=False)
    p_te, thr = load_preds(name, "test").loc[y_te.index], s["threshold"]

    components = s["params"] if s["family"] == "ens" else {name: 1.0}
    columns = {m: df.set_index("model").loc[m, "columns"] for m in components}
    (out / "final_model.json").write_text(json.dumps({
        "model": name, "components": components, "columns": columns, "threshold": thr,
        "feature_version": feature_version()}, indent=2, ensure_ascii=False), encoding="utf-8")

    tn, fp, fn, tp = confusion_matrix(y_te, p_te >= thr).ravel()
    report = {"model": name, "oof": s["oof"], "test": s["test"],
              "confusion": {"tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)}}
    (out / "final_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    threshold_table(y_te, p_te).to_csv(out / "threshold_table_test.csv", index=False)

    prec, rec, _ = precision_recall_curve(y_te, p_te)
    plt.plot(rec, prec)
    plt.scatter(s["test"]["recall"], s["test"]["precision"], c="red", zorder=3, label=f"threshold {thr:.3f}")
    plt.xlabel("Recall"), plt.ylabel("Precision"), plt.title(f"PR curve (test) — {name}"), plt.legend()
    plt.savefig(out / "pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[최종] {name}\nOOF  {fmt(s['oof'])}\nTEST {fmt(s['test'])}\n혼동행렬 {report['confusion']}")
    print(f"SHAP: " + " / ".join(f"python analysis/shap_report.py --model {m}" for m in components))
    if not dry:
        summary.main()
    return report


if __name__ == "__main__":
    ap = C.parser()
    ap.add_argument("--model", default=FINAL)
    a = C.parse(ap)
    main(a.model, a.dry)
