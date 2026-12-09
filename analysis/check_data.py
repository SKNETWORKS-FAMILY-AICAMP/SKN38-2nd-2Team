"""변수 파일 점검 (모델 돌리기 전)
기본  : 행·열 수, ID, 이탈률, 결측, 상수·중복 열
의심값: 음수, 0 비율 과다(결측을 0으로 채웠을 가능성), 이상치(99.9% 분위 대비 최대값)
누수  : 변수 하나로 본 AUC ≥ 0.90 / 값=0 그룹 이탈률 ≥ 전체의 3배 (집계 기간이 정답 기간과 겹칠 때 흔함)
수집  : 결측 0% → 기록 없는 회원 제외(inner join)·0 대체 여부 확인
출력  : results/{데이터}/0_data_check.csv
실행  : python analysis/check_data.py --data sample_set.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import config as C
from common.data import read_features


def main():
    df = read_features()
    y = df[C.TARGET]
    X = df.drop(columns=[C.TARGET, C.SPLIT_COL], errors="ignore").select_dtypes("number")
    print(f"[{C.FEATURE_FILE.name}] {len(df):,}행 × {X.shape[1]}변수 | 이탈 {y.sum():,}명 ({y.mean():.3f})"
          f" | 비숫자 열 {list(df.columns.difference(X.columns).drop(C.TARGET, errors='ignore')) or '-'}")

    auc = X.apply(lambda c: roc_auc_score(y[c.notna()], c.dropna()) if c.nunique() > 1 else 0.5)
    t = pd.DataFrame({
        "na": X.isna().mean(), "zero": (X == 0).mean(), "neg": (X < 0).mean(), "nuniq": X.nunique(),
        "min": X.min(), "q999": X.quantile(0.999), "max": X.max(),
        "mean_churn0": X[y == 0].mean(), "mean_churn1": X[y == 1].mean(),
        "auc": auc, "auc_strength": (auc - 0.5).abs() + 0.5,
        "churn_if_zero": X.eq(0).apply(lambda m: y[m].mean() if m.mean() >= 0.01 else float("nan")),
    }).sort_values("auc_strength", ascending=False)
    t["flag"] = [", ".join(f for f, ok in [
        ("누수의심", r.auc_strength >= 0.9), ("0그룹 이탈↑", r.churn_if_zero >= 3 * y.mean()), ("상수", r.nuniq <= 1), ("결측多", r.na > 0.5),
        ("0多", r.zero > 0.5 and r.nuniq > 2), ("음수", r.neg > 0), ("이상치", r.max > 10 * abs(r.q999) > 0)] if ok)
        for r in t.itertuples()]
    h = pd.Series({c: pd.util.hash_pandas_object(X[c], index=False).sum() for c in X})
    t.to_csv(C.RESULTS / "0_data_check.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())
    print(f"\n중복 열: {list(h.index[h.duplicated()]) or '-'} | 중복 행: {df.duplicated().sum()}"
          f" | 결측 없는 행이 전부 0인 행: {(X.fillna(0) == 0).all(axis=1).sum()}")
    return t


if __name__ == "__main__":
    C.parse(C.parser())
    main()
