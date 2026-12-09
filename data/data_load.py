from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_DATA_DIR = Path("C:/Users/playdata2/Downloads/kkbox-churn-prediction-challenge")
DEFAULT_TRAIN_PATH = DEFAULT_DATA_DIR / "train/train.csv"
DEFAULT_TRANSACTIONS_PATH = DEFAULT_DATA_DIR / "transactions/transactions.csv"
DEFAULT_MEMBERS_PATH = DEFAULT_DATA_DIR / "members_v3/members_v3.csv"
DEFAULT_USER_LOGS_PATH = DEFAULT_DATA_DIR / "user_logs/user_logs.csv"

DEFAULT_CUTOFF_DATE = "2017-02-28"
DEFAULT_REF_DATE = "2017-03-01"
MAX_DAILY_SECS = 86400.0


def _normalize_msno_index(msno_list: Iterable[str]) -> pd.Index:
    """중복을 제거한 고유 msno 인덱스를 반환합니다."""
    return pd.Index(pd.Series(list(msno_list)).dropna().unique(), name="msno")


def _filter_by_msno_chunks(
    file_path: str | Path,
    target_msno: set[str],
    chunksize: int = 500_000,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """대용량 CSV를 청크 단위로 읽어 대상 msno 행만 필터링합니다."""
    matched_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(file_path, chunksize=chunksize, usecols=usecols):
        filtered = chunk[chunk["msno"].isin(target_msno)]
        if not filtered.empty:
            matched_chunks.append(filtered)

    if not matched_chunks:
        return pd.DataFrame()
    return pd.concat(matched_chunks, ignore_index=True)


def load_train_data(train_path: str | Path = DEFAULT_TRAIN_PATH) -> pd.DataFrame:
    """학습 대상(msno, is_churn) 데이터를 불러옵니다."""
    return pd.read_csv(train_path)


def extract_transaction_features(
    msno_list: Iterable[str],
    transaction_path: str | Path = DEFAULT_TRANSACTIONS_PATH,
    chunksize: int = 500_000,
    cutoff_date: str | pd.Timestamp | None = DEFAULT_CUTOFF_DATE,
) -> pd.DataFrame:
    """결제 이력 기반 피처 데이터프레임을 반환합니다.

    반환 컬럼:
        ["last_plan_days", "cancel_ratio", "last_ok_renew",
         "daily_plan_price", "is_discounted", "tx_cnt"]
    """
    output_cols = [
        "last_plan_days",
        "cancel_ratio",
        "last_ok_renew",
        "daily_plan_price",
        "is_discounted",
        "tx_cnt",
    ]
    ordered_msno = _normalize_msno_index(msno_list)
    target_msno = set(ordered_msno)

    if not target_msno:
        empty_df = pd.DataFrame(columns=output_cols)
        empty_df.index.name = "msno"
        return empty_df

    tx_df = _filter_by_msno_chunks(transaction_path, target_msno, chunksize=chunksize)
    if tx_df.empty:
        result = pd.DataFrame(0.0, index=ordered_msno, columns=output_cols)
        for col in ["last_ok_renew", "is_discounted", "tx_cnt"]:
            result[col] = result[col].astype(int)
        return result

    tx_df["tx_dt"] = pd.to_datetime(
        tx_df["transaction_date"].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    if cutoff_date is not None:
        cutoff_ts = pd.Timestamp(cutoff_date)
        tx_df = tx_df[tx_df["tx_dt"] <= cutoff_ts].copy()

    if tx_df.empty:
        result = pd.DataFrame(0.0, index=ordered_msno, columns=output_cols)
        for col in ["last_ok_renew", "is_discounted", "tx_cnt"]:
            result[col] = result[col].astype(int)
        return result

    tx_df["exp_dt"] = pd.to_datetime(
        tx_df["membership_expire_date"].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    for col in [
        "payment_plan_days",
        "plan_list_price",
        "actual_amount_paid",
        "is_auto_renew",
        "is_cancel",
    ]:
        tx_df[col] = pd.to_numeric(tx_df[col], errors="coerce").fillna(0.0)

    tx_df["is_disc_tx"] = (
        tx_df["actual_amount_paid"] < tx_df["plan_list_price"]
    ).astype(int)

    # 회원별 전체 거래 집계
    agg_tx = tx_df.groupby("msno").agg(
        tx_cnt=("payment_plan_days", "count"),
        cancel_ratio=("is_cancel", "mean"),
        is_discounted=("is_disc_tx", lambda s: int((s > 0).any())),
    )

    # 회원별 마지막 거래 기준 피처
    tx_sorted = tx_df.sort_values(["msno", "tx_dt", "exp_dt"]).copy()
    last_tx = tx_sorted.groupby("msno", as_index=False).last().set_index("msno")

    plan_days_safe = last_tx["payment_plan_days"].replace(0, np.nan)
    last_tx["daily_plan_price"] = last_tx["plan_list_price"] / plan_days_safe
    last_tx["last_ok_renew"] = (
        (last_tx["is_auto_renew"] == 1) & (last_tx["is_cancel"] == 0)
    ).astype(int)

    last_feat = pd.DataFrame(
        {
            "last_plan_days": last_tx["payment_plan_days"],
            "last_ok_renew": last_tx["last_ok_renew"],
            "daily_plan_price": last_tx["daily_plan_price"],
        },
        index=last_tx.index,
    )

    result = (
        agg_tx.join(last_feat, how="left")
        .reindex(ordered_msno)[output_cols]
    )

    result["tx_cnt"] = result["tx_cnt"].fillna(0).astype(int)
    result["is_discounted"] = result["is_discounted"].fillna(0).astype(int)
    result["last_ok_renew"] = result["last_ok_renew"].fillna(0).astype(int)
    result["cancel_ratio"] = result["cancel_ratio"].fillna(0.0).astype(float)
    result["last_plan_days"] = result["last_plan_days"].fillna(0.0).astype(float)
    result["daily_plan_price"] = result["daily_plan_price"].fillna(0.0).astype(float)

    return result[output_cols]


def extract_member_features(
    msno_list: Iterable[str],
    members_path: str | Path = DEFAULT_MEMBERS_PATH,
    chunksize: int = 500_000,
    ref_date: str | pd.Timestamp = DEFAULT_REF_DATE,
) -> pd.DataFrame:
    """회원 정보 기반 피처 데이터프레임을 반환합니다.

    반환 컬럼:
        ["tenure_days", "registered_via", "city"]
    """
    output_cols = ["tenure_days", "registered_via", "city"]
    ordered_msno = _normalize_msno_index(msno_list)
    target_msno = set(ordered_msno)

    if not target_msno:
        empty_df = pd.DataFrame(columns=output_cols)
        empty_df.index.name = "msno"
        return empty_df

    members_df = _filter_by_msno_chunks(members_path, target_msno, chunksize=chunksize)
    if members_df.empty:
        return pd.DataFrame(np.nan, index=ordered_msno, columns=output_cols)

    members_df = members_df.drop_duplicates(subset=["msno"], keep="last")

    ref_ts = pd.Timestamp(ref_date)
    reg_dt = pd.to_datetime(
        members_df["registration_init_time"].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    tenure_days = (ref_ts - reg_dt).dt.days.astype(float)
    registered_via = pd.to_numeric(members_df["registered_via"], errors="coerce")
    city = pd.to_numeric(members_df["city"], errors="coerce")

    feat_df = pd.DataFrame(
        {
            "msno": members_df["msno"],
            "tenure_days": tenure_days,
            "registered_via": registered_via,
            "city": city,
        }
    ).set_index("msno")

    return feat_df.reindex(ordered_msno)[output_cols]


def extract_user_logs_features(
    msno_list: Iterable[str],
    user_logs_path: str | Path = DEFAULT_USER_LOGS_PATH,
    chunksize: int = 500_000,
    cutoff_date: str | pd.Timestamp | None = DEFAULT_CUTOFF_DATE,
) -> pd.DataFrame:
    """청취 로그 기반 피처 데이터프레임을 반환합니다.

    반환 컬럼:
        ["secs_7d_sum", "secs_7d_mean",
         "secs_14d_sum", "secs_14d_mean",
         "secs_30d_sum", "secs_30d_mean",
         "secs_trend_14d", "days_since_last_log",
         "ration_almost", "ratio_25", "unique_mean",
         "total_day", "monthly_total_sec_mean"]

    참고:
        - `total_secs`는 `[0, 86400]` 범위로 클리핑하여 집계합니다.
        - `monthly_total_sec_mean`은 회원별 전체 `total_secs` 합계를 실제 사용일수(`total_day`)로
          나눈 전체 일평균 청취 시간(`total_secs_sum / total_day`)을 저장합니다.
    """
    output_cols = [
        "secs_7d_sum",
        "secs_7d_mean",
        "secs_14d_sum",
        "secs_14d_mean",
        "secs_30d_sum",
        "secs_30d_mean",
        "secs_trend_14d",
        "days_since_last_log",
        "ration_almost",
        "ratio_25",
        "unique_mean",
        "total_day",
        "monthly_total_sec_mean",
    ]
    ordered_msno = _normalize_msno_index(msno_list)
    target_msno = set(ordered_msno)

    if not target_msno:
        empty_df = pd.DataFrame(columns=output_cols)
        empty_df.index.name = "msno"
        return empty_df

    logs_df = _filter_by_msno_chunks(user_logs_path, target_msno, chunksize=chunksize)
    if logs_df.empty:
        result = pd.DataFrame(0.0, index=ordered_msno, columns=output_cols)
        result["total_day"] = result["total_day"].astype(int)
        return result

    logs_df["log_dt"] = pd.to_datetime(
        logs_df["date"].astype("Int64").astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    logs_df = logs_df.dropna(subset=["log_dt"]).copy()

    if cutoff_date is not None:
        cutoff_ts = pd.Timestamp(cutoff_date)
        logs_df = logs_df[logs_df["log_dt"] <= cutoff_ts].copy()
    else:
        cutoff_ts = logs_df["log_dt"].max()

    if logs_df.empty:
        result = pd.DataFrame(0.0, index=ordered_msno, columns=output_cols)
        result["total_day"] = result["total_day"].astype(int)
        return result

    play_cols = [
        c for c in ["num_25", "num_50", "num_75", "num_985", "num_100"] if c in logs_df.columns
    ]
    for col in play_cols + ["num_unq", "total_secs"]:
        if col in logs_df.columns:
            logs_df[col] = pd.to_numeric(logs_df[col], errors="coerce").fillna(0.0)

    # 하루(86,400초) 초과 및 0 미만 청취 시간 클리핑
    logs_df["total_secs"] = np.clip(logs_df["total_secs"], 0.0, MAX_DAILY_SECS)

    total_played = (
        logs_df[play_cols].sum(axis=1)
        if play_cols
        else pd.Series(0.0, index=logs_df.index)
    )
    almost_played = logs_df.get("num_985", 0.0) + logs_df.get("num_100", 0.0)

    logs_df["_row_ration_almost"] = np.where(
        total_played > 0, almost_played / total_played, 0.0
    )
    logs_df["_row_ratio_25"] = np.where(
        total_played > 0, logs_df.get("num_25", 0.0) / total_played, 0.0
    )
    logs_df["_days_ago"] = (cutoff_ts - logs_df["log_dt"]).dt.days

    # 전체 기간 기본 요약 및 전체 total_secs 합계
    agg_logs = logs_df.groupby("msno").agg(
        days_since_last_log=("_days_ago", "min"),
        ration_almost=("_row_ration_almost", "mean"),
        ratio_25=("_row_ratio_25", "mean"),
        unique_mean=("num_unq", "mean"),
        total_day=("log_dt", "nunique"),
        _total_secs_sum=("total_secs", "sum"),
    )

    # 최근 7 / 14 / 30일 합계 및 평균
    win_parts: dict[str, pd.Series] = {}
    for days in (7, 14, 30):
        sub = logs_df[(logs_df["_days_ago"] >= 0) & (logs_df["_days_ago"] < days)]
        win_parts[f"secs_{days}d_sum"] = sub.groupby("msno")["total_secs"].sum()
        win_parts[f"secs_{days}d_mean"] = sub.groupby("msno")["total_secs"].mean()

    # 최근 14일 합계 - 직전 14일(14~27일 전) 합계
    recent_14d_sum = win_parts["secs_14d_sum"].reindex(ordered_msno).fillna(0.0)
    prev_14d_sum = (
        logs_df[(logs_df["_days_ago"] >= 14) & (logs_df["_days_ago"] < 28)]
        .groupby("msno")["total_secs"]
        .sum()
        .reindex(ordered_msno)
        .fillna(0.0)
    )
    win_parts["secs_trend_14d"] = recent_14d_sum - prev_14d_sum

    # 회원별 전체 청취 시간 합계 / 실제 사용일수(total_day)
    total_day_safe = agg_logs["total_day"].replace(0, np.nan)
    agg_logs["monthly_total_sec_mean"] = (
        (agg_logs["_total_secs_sum"] / total_day_safe).fillna(0.0)
    )

    result = agg_logs.drop(columns=["_total_secs_sum"]).join(
        pd.DataFrame(win_parts), how="left"
    )
    result = result.reindex(ordered_msno)[output_cols]

    result["total_day"] = result["total_day"].fillna(0).astype(int)
    for col in output_cols:
        if col != "total_day":
            result[col] = result[col].fillna(0.0).astype(float)

    return result[output_cols]


def build_feature_dataset(
    sample_df: pd.DataFrame,
    transaction_path: str | Path = DEFAULT_TRANSACTIONS_PATH,
    members_path: str | Path = DEFAULT_MEMBERS_PATH,
    user_logs_path: str | Path = DEFAULT_USER_LOGS_PATH,
    chunksize: int = 500_000,
    cutoff_date: str | pd.Timestamp | None = DEFAULT_CUTOFF_DATE,
    ref_date: str | pd.Timestamp = DEFAULT_REF_DATE,
    dropna: bool = False,
) -> pd.DataFrame:
    """샘플링된 사용자(msno, is_churn)에 결제/회원/로그 피처를 결합한 데이터프레임을 반환합니다."""
    msno_series = sample_df["msno"]

    tx_feat = extract_transaction_features(
        msno_series,
        transaction_path=transaction_path,
        chunksize=chunksize,
        cutoff_date=cutoff_date,
    )
    member_feat = extract_member_features(
        msno_series,
        members_path=members_path,
        chunksize=chunksize,
        ref_date=ref_date,
    )
    log_feat = extract_user_logs_features(
        msno_series,
        user_logs_path=user_logs_path,
        chunksize=chunksize,
        cutoff_date=cutoff_date,
    )

    combined = (
        sample_df[["msno", "is_churn"]]
        .drop_duplicates(subset=["msno"])
        .set_index("msno")
        .join(tx_feat, how="left")
        .join(member_feat, how="left")
        .join(log_feat, how="left")
        .reset_index()
    )

    if dropna:
        combined = combined.dropna().reset_index(drop=True)

    return combined