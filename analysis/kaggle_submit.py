"""캐글 제출 파일 만들기 (WSDM - KKBox's Churn Prediction Challenge · v2 리더보드)
1) 변수: 제출 대상(sample_submission_v2, 약 90만 명) → data/kaggle_test_features.parquet (처음 1번, 약 30분)
   기준일 = 2017-03-31 (학습 변수 2017-02-28의 한 달 뒤) · 계산식 = data/data_load.py와 동일
   결제 = transactions + transactions_v2 (겹치는 행 제거) / 로그 = user_logs(7z 그대로 스트리밍) + user_logs_v2 / 회원 = members_v3
2) 예측: results/{데이터}/_models/{모델}.pkl → results/{데이터}/kaggle/submission_{모델}.csv (msno, is_churn = 이탈 확률)
실행: python analysis/kaggle_submit.py --data sample_set.csv --model xgb_base   (--check: 로그 계산식 검증만)
원본: data/kkbox-churn-prediction-challenge/ (7z 압축 해제본은 raw/, user_logs.csv.7z는 압축 그대로) · 7zz 필요 (brew install sevenzip)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import subprocess
import tempfile
import time
import joblib
import numpy as np
import pandas as pd
from common import config as C

sys.path.insert(0, str(C.DATA_DIR))
from data_load import MAX_DAILY_SECS, _filter_by_msno_chunks, extract_member_features, extract_transaction_features, \
    extract_user_logs_features

SRC = C.DATA_DIR / "kkbox-churn-prediction-challenge"
RAW = SRC / "raw"
FEAT = C.DATA_DIR / "kaggle_test_features.parquet"
CUT, REF = pd.Timestamp("2017-03-31"), "2017-04-01"  # 변수 기준일 · 가입 기간 기준일
D0 = pd.Timestamp("2015-01-01")                       # 로그 시작일 (날짜 비트맵 0번)
ND = (CUT - D0).days + 1
PLAY = ["num_25", "num_50", "num_75", "num_985", "num_100"]
LOG_COLS = ["secs_7d_sum", "secs_7d_mean", "secs_14d_sum", "secs_14d_mean", "secs_30d_sum", "secs_30d_mean",
            "secs_trend_14d", "days_since_last_log", "ration_almost", "ratio_25", "unique_mean", "total_day",
            "monthly_total_sec_mean"]


class LogAgg:
    """청취 로그를 청크 단위로 누적 집계 (전체를 메모리에 올리지 않음) → data_load.extract_user_logs_features와 같은 값"""

    def __init__(self, ids):
        self.ix, n = pd.Index(ids), len(ids)
        self.day = np.zeros((n, ND), dtype=bool)  # 회원 × 날짜 청취 여부 (total_day = 고유 날짜 수)
        self.s = {k: np.zeros(n) for k in ["rows", "almost", "r25", "unq", "secs", "s7", "c7", "s14", "c14", "s30", "c30", "p14"]}
        self.n_rows = 0

    def add(self, ch):
        i = self.ix.get_indexer(ch["msno"])
        ch, i = ch[i >= 0], i[i >= 0]
        dt = pd.to_datetime(ch["date"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
        keep = dt.notna().values & (dt <= CUT).values
        ch, i, dt = ch[keep], i[keep], dt[keep]
        if not len(ch):
            return
        d = (dt - D0).dt.days.values
        assert d.min() >= 0, f"로그 시작일 {D0.date()} 이전 날짜 있음"
        ago = ND - 1 - d  # 기준일로부터 며칠 전
        play = ch[PLAY].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        tp = play.sum(axis=1).values
        with np.errstate(divide="ignore", invalid="ignore"):
            almost = np.where(tp > 0, (play["num_985"] + play["num_100"]).values / tp, 0.0)
            r25 = np.where(tp > 0, play["num_25"].values / tp, 0.0)
        unq = pd.to_numeric(ch["num_unq"], errors="coerce").fillna(0.0).values
        secs = np.clip(pd.to_numeric(ch["total_secs"], errors="coerce").fillna(0.0).values, 0.0, MAX_DAILY_SECS)
        n, s = len(self.ix), self.s
        add = lambda k, w, m=slice(None): s.__setitem__(k, s[k] + np.bincount(i[m], weights=w[m] if w is not None else None, minlength=n))
        add("rows", None), add("almost", almost), add("r25", r25), add("unq", unq), add("secs", secs)
        for w in (7, 14, 30):
            m = ago < w
            add(f"s{w}", secs, m), add(f"c{w}", None, m)
        add("p14", secs, (ago >= 14) & (ago < 28))
        self.day[i, d] = True
        self.n_rows += len(ch)

    def result(self):
        s, has = self.s, self.s["rows"] > 0
        div = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)
        total_day = self.day.sum(axis=1)
        last_ago = np.argmax(self.day[:, ::-1], axis=1)  # 마지막 청취일이 기준일로부터 며칠 전
        out = pd.DataFrame({
            "secs_7d_sum": s["s7"], "secs_7d_mean": div(s["s7"], s["c7"]),
            "secs_14d_sum": s["s14"], "secs_14d_mean": div(s["s14"], s["c14"]),
            "secs_30d_sum": s["s30"], "secs_30d_mean": div(s["s30"], s["c30"]),
            "secs_trend_14d": s["s14"] - s["p14"], "days_since_last_log": np.where(has, last_ago, 0).astype(float),
            "ration_almost": div(s["almost"], s["rows"]), "ratio_25": div(s["r25"], s["rows"]),
            "unique_mean": div(s["unq"], s["rows"]), "total_day": total_day.astype(int),
            "monthly_total_sec_mean": div(s["secs"], total_day.astype(float))}, index=self.ix)
        out.index.name = "msno"
        return out[LOG_COLS]


def read_logs(agg, path, label, chunk=5_000_000):
    """CSV 또는 7z(압축 그대로 7zz로 스트리밍) → agg에 누적"""
    t = time.time()
    proc = subprocess.Popen(["7zz", "e", "-so", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) \
        if path.suffix == ".7z" else None
    src = proc.stdout if proc else path
    for k, ch in enumerate(pd.read_csv(src, chunksize=chunk, dtype={"msno": str})):
        agg.add(ch)
        print(f"  [{label}] {(k + 1) * chunk / 1e6:,.0f}M행 읽음 · 대상 누적 {agg.n_rows / 1e6:,.1f}M행 · {time.time() - t:,.0f}초", flush=True)
    if proc:
        assert proc.wait() == 0, f"{path.name} 압축 해제 실패"


def build():
    """제출 대상 변수 22개 → FEAT"""
    ids = pd.read_csv(RAW / "sample_submission_v2.csv", usecols=["msno"])["msno"]
    target = set(ids)
    print(f"[대상] sample_submission_v2 {len(ids):,}명 · 기준일 {CUT.date()}")
    t = time.time()
    # 결제: v1 + v2 (v2는 2015년부터 겹치는 행 포함) → 같은 행 제거 → data_load 계산식 그대로
    tx = pd.concat([_filter_by_msno_chunks(RAW / f, target) for f in ("transactions.csv", "transactions_v2.csv")], ignore_index=True)
    n0 = len(tx)
    tx = tx.drop_duplicates()
    print(f"[결제] {n0:,}행 → 겹침 제거 {n0 - len(tx):,}행 → {len(tx):,}행 · {time.time() - t:,.0f}초")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "tx.csv"
        tx.to_csv(f, index=False)
        del tx
        tx_feat = extract_transaction_features(ids, transaction_path=f, cutoff_date=CUT)
    mem_feat = extract_member_features(ids, members_path=RAW / "members_v3.csv", ref_date=REF)
    print(f"[결제·회원] 완료 · {time.time() - t:,.0f}초")
    # 로그: user_logs(~2017-02) + user_logs_v2(2017-03)
    agg = LogAgg(pd.Index(ids))
    read_logs(agg, RAW / "user_logs_v2.csv", "user_logs_v2")
    read_logs(agg, SRC / "user_logs.csv.7z", "user_logs")
    X = tx_feat.join(mem_feat).join(agg.result())
    X.to_parquet(FEAT)
    print(f"[저장] {FEAT.relative_to(C.ROOT)} {X.shape} · 총 {time.time() - t:,.0f}초")
    return X


def check(n=20_000):
    """로그 누적 집계 = data_load 계산식 확인 (user_logs_v2, 회원 n명)"""
    ids = pd.read_csv(RAW / "sample_submission_v2.csv", usecols=["msno"])["msno"].sample(n, random_state=C.RANDOM_STATE)
    ref = extract_user_logs_features(ids, user_logs_path=RAW / "user_logs_v2.csv", cutoff_date=CUT)
    agg = LogAgg(pd.Index(ids))
    read_logs(agg, RAW / "user_logs_v2.csv", "check")
    got = agg.result()
    diff = (got - ref.reindex(got.index)).abs().max()
    print("[검증] 열별 최대 차이\n" + diff.to_string())
    assert (diff < 1e-6).all(), "계산식 불일치"


def predict(model):
    """FEAT + 학습된 모델 → 제출 CSV"""
    X = pd.read_parquet(FEAT)
    cols = json.loads((C.SCORE_DIR / f"{model}.json").read_text(encoding="utf-8"))["columns"]
    m = joblib.load(C.MODEL_DIR / f"{model}.pkl")
    sub = pd.read_csv(RAW / "sample_submission_v2.csv", usecols=["msno"])
    p = m.predict_proba(X.loc[sub["msno"], cols])[:, 1]
    sub["is_churn"] = p
    out = C.RESULTS / "kaggle" / f"submission_{model}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    q = np.quantile(p, [.5, .9, .99])
    print(f"[제출] {out.relative_to(C.ROOT)} · {len(sub):,}행 · 결측 {int(np.isnan(p).sum())} · 평균 확률 {p.mean():.4f}"
          f" · 중앙 {q[0]:.4f} · 상위10% {q[1]:.4f} · 상위1% {q[2]:.4f}")
    return out


if __name__ == "__main__":
    ap = C.parser()
    ap.add_argument("--model", default="xgb_base", help="results/{데이터}/_models/ 의 모델 이름")
    ap.add_argument("--rebuild", action="store_true", help="변수 파일 다시 만들기")
    ap.add_argument("--check", action="store_true", help="로그 계산식 검증만")
    a = C.parse(ap)
    if a.check:
        check()
    else:
        if a.rebuild or not FEAT.exists():
            build()
        predict(a.model)
