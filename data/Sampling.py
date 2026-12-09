from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from data_load import (
    DEFAULT_CUTOFF_DATE,
    DEFAULT_MEMBERS_PATH,
    DEFAULT_REF_DATE,
    DEFAULT_TRAIN_PATH,
    DEFAULT_TRANSACTIONS_PATH,
    DEFAULT_USER_LOGS_PATH,
    build_feature_dataset,
    load_train_data,
)

try:
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier

    HAS_LIGHTGBM = False


def _format_sec(seconds: float) -> str:
    """초 단위를 '12.3s' 또는 '2m 15.4s' 형태로 보기 쉽게 변환합니다."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    mins, secs = divmod(seconds, 60)
    return f"{int(mins)}m {secs:.2f}s"


def sample_stratified(
    train_df: pd.DataFrame,
    sample_size: int = 1000,
    random_state: int = 42,
    target_col: str = "is_churn",
) -> pd.DataFrame:
    """이탈(is_churn) 비율을 유지하며 지정 인원을 층화추출합니다."""
    if sample_size >= len(train_df):
        return train_df.sample(frac=1.0, random_state=random_state).reset_index(
            drop=True
        )

    sampled_df, _ = train_test_split(
        train_df,
        train_size=sample_size,
        stratify=train_df[target_col],
        random_state=random_state,
    )
    return sampled_df.reset_index(drop=True)


def create_estimator(random_state: int):
    """하이퍼파라미터 튜닝용 분류 모델을 반환합니다."""
    if HAS_LIGHTGBM:
        return LGBMClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=300,
        random_state=random_state,
    )


def get_param_distributions() -> dict:
    """RandomizedSearchCV용 탐색 파라미터 공간을 반환합니다."""
    if HAS_LIGHTGBM:
        return {
            "learning_rate": uniform(0.01, 0.14),
            "num_leaves": randint(15, 64),
            "max_depth": randint(3, 12),
            "min_child_samples": randint(10, 50),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4),
        }
    return {
        "learning_rate": uniform(0.01, 0.14),
        "max_leaf_nodes": randint(15, 64),
        "max_depth": randint(3, 12),
        "min_samples_leaf": randint(10, 50),
    }


def preprocess_features(
    dataset_df: pd.DataFrame, target_col: str = "is_churn"
) -> tuple[pd.DataFrame, pd.Series]:
    """학습용 피처(X)와 타깃(y)을 준비합니다."""
    feature_cols = [c for c in dataset_df.columns if c not in ["msno", target_col]]
    X = dataset_df[feature_cols].copy()
    y = dataset_df[target_col].astype(int)

    for cat_col in ["registered_via", "city"]:
        if cat_col in X.columns:
            X[cat_col] = X[cat_col].fillna(-1).astype(int)

    return X, y


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """임계값 후보군 중 F1-score를 최대화하는 임계값과 점수를 반환합니다."""
    thresholds = np.linspace(0.05, 0.90, 86)
    best_th = 0.5
    best_f1 = -1.0
    for th in thresholds:
        preds = (y_prob >= th).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return best_th, float(best_f1)


def evaluate_feature_dataframe(
    dataset_df: pd.DataFrame,
    random_state: int,
    n_iter: int = 15,
    cv_splits: int = 5,
    search_scoring: str = "neg_log_loss",
    target_col: str = "is_churn",
) -> tuple[dict, pd.Series, pd.Series]:
    """피처 데이터프레임을 받아 튜닝, OOF 지표 산출, Feature Importance를 계산합니다."""
    X, y = preprocess_features(dataset_df, target_col=target_col)

    min_class_count = int(y.value_counts().min())
    effective_splits = max(2, min(cv_splits, min_class_count))
    cv = StratifiedKFold(
        n_splits=effective_splits, shuffle=True, random_state=random_state
    )

    # 1) 하이퍼파라미터 튜닝 시간 측정
    t0 = time.perf_counter()
    search = RandomizedSearchCV(
        estimator=create_estimator(random_state=random_state),
        param_distributions=get_param_distributions(),
        n_iter=n_iter,
        scoring=search_scoring,
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
        error_score="raise",
    )
    search.fit(X, y)
    tuning_sec = time.perf_counter() - t0
    best_est = search.best_estimator_

    # 2) OOF 예측 및 Permutation Importance 시간 측정
    t1 = time.perf_counter()
    oof_prob = cross_val_predict(
        clone(best_est),
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    oof_log_loss = float(log_loss(y, oof_prob))
    oof_roc_auc = float(roc_auc_score(y, oof_prob))
    oof_f1_05 = float(f1_score(y, (oof_prob >= 0.5).astype(int), zero_division=0))
    best_th, oof_f1_opt = find_best_f1_threshold(y.to_numpy(), oof_prob)

    if hasattr(best_est, "feature_importances_"):
        split_imp = pd.Series(
            best_est.feature_importances_, index=X.columns, dtype=float
        )
    else:
        fallback_perm = permutation_importance(
            best_est,
            X,
            y,
            scoring="neg_log_loss",
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
        split_imp = pd.Series(
            fallback_perm.importances_mean, index=X.columns, dtype=float
        )

    fold_perm_scores: list[np.ndarray] = []
    for train_idx, val_idx in cv.split(X, y):
        fold_model = clone(best_est)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        perm = permutation_importance(
            fold_model,
            X.iloc[val_idx],
            y.iloc[val_idx],
            scoring="neg_log_loss",
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
        fold_perm_scores.append(perm.importances_mean)

    perm_imp = pd.Series(
        np.mean(fold_perm_scores, axis=0), index=X.columns, dtype=float
    )
    eval_imp_sec = time.perf_counter() - t1

    metrics = {
        "random_state": random_state,
        "n_rows": len(dataset_df),
        "n_features": X.shape[1],
        "churn_rate": round(float(y.mean()), 4),
        "log_loss": round(oof_log_loss, 5),
        "roc_auc": round(oof_roc_auc, 5),
        "f1_at_0.5": round(oof_f1_05, 5),
        "best_th": round(best_th, 2),
        "f1_best_th": round(oof_f1_opt, 5),
        "tuning_sec": round(tuning_sec, 2),
        "eval_imp_sec": round(eval_imp_sec, 2),
        "best_params": search.best_params_,
    }
    return metrics, split_imp, perm_imp


def run_repeated_sampling_check(
    random_states: list[int] | None = None,
    sample_size: int = 1000,
    n_iter: int = 15,
    search_scoring: str = "neg_log_loss",
    cutoff_date: str | pd.Timestamp | None = DEFAULT_CUTOFF_DATE,
    ref_date: str | pd.Timestamp = DEFAULT_REF_DATE,
    save_csv: bool = False,
    output_dir: str | Path = ".",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """여러 random_state로 층화추출 후 피처 DF를 생성하고 성능 및 소요 시간을 측정합니다."""
    if random_states is None:
        random_states = [42, 100, 2024, 777, 999]

    run_start = time.perf_counter()

    t_load = time.perf_counter()
    print("[진행] train 데이터 로딩 중...")
    train_df = load_train_data(DEFAULT_TRAIN_PATH)
    load_sec = time.perf_counter() - t_load
    print(f"[완료] train 로딩 ({_format_sec(load_sec)}) | 전체 행 수: {len(train_df):,}")

    metric_rows: list[dict] = []
    split_imp_list: list[pd.Series] = []
    perm_imp_list: list[pd.Series] = []

    total_seeds = len(random_states)
    
    out_path = Path(output_dir)
    if save_csv:
        out_path.mkdir(parents=True, exist_ok=True)

    for idx, seed in enumerate(random_states, start=1):
        seed_start = time.perf_counter()
        print(f"\n--- [{idx}/{total_seeds}] random_state={seed} 시작 ---")

        t_samp = time.perf_counter()
        sampled_msno_df = sample_stratified(
            train_df, sample_size=sample_size, random_state=seed
        )
        sample_sec = time.perf_counter() - t_samp
        print(f"  1) 층화추출 완료: {_format_sec(sample_sec)} ({len(sampled_msno_df):,}명)")

        t_feat = time.perf_counter()
        print("  2) 피처 데이터프레임 생성 중 (transactions / members / user_logs)...")
        featured_df = build_feature_dataset(
            sampled_msno_df,
            transaction_path=DEFAULT_TRANSACTIONS_PATH,
            members_path=DEFAULT_MEMBERS_PATH,
            user_logs_path=DEFAULT_USER_LOGS_PATH,
            cutoff_date=cutoff_date,
            ref_date=ref_date,
            dropna=False,
        )
        feature_sec = time.perf_counter() - t_feat
        print(f"  2) 피처 생성 완료: {_format_sec(feature_sec)}")
        
        if save_csv:
            csv_file = out_path / f"features_{sample_size}_seed_{seed}.csv"
            featured_df.to_csv(csv_file, index=False)
            print(f"  -> CSV 저장 완료: {csv_file}")
        
        print("  3~4) 하이퍼파라미터 튜닝 및 OOF 평가/중요도 계산 중...")
        metrics, split_imp, perm_imp = evaluate_feature_dataframe(
            featured_df,
            random_state=seed,
            n_iter=n_iter,
            search_scoring=search_scoring,
        )
        seed_total_sec = time.perf_counter() - seed_start

        metrics["sample_sec"] = round(sample_sec, 2)
        metrics["feature_sec"] = round(feature_sec, 2)
        metrics["seed_total_sec"] = round(seed_total_sec, 2)

        metric_rows.append(metrics)
        split_imp_list.append(split_imp)
        perm_imp_list.append(perm_imp)

        print(
            f"  3) 튜닝 완료: {_format_sec(metrics['tuning_sec'])} | "
            f"4) 평가·중요도 완료: {_format_sec(metrics['eval_imp_sec'])} | "
            f"시드 합계: {_format_sec(seed_total_sec)}"
        )
        print(
            f"  [결과 seed={seed}] log_loss={metrics['log_loss']:.5f} | "
            f"roc_auc={metrics['roc_auc']:.5f} | f1(0.5)={metrics['f1_at_0.5']:.5f} | "
            f"f1(best={metrics['best_th']:.2f})={metrics['f1_best_th']:.5f}"
        )

    metrics_df = pd.DataFrame(metric_rows)

    print("\n=== 반복 층화추출 평가지표 요약 (시드별 평균 / 표준편차) ===")
    for col in ["log_loss", "roc_auc", "f1_at_0.5", "f1_best_th"]:
        s = metrics_df[col]
        print(
            f"{col:12s} | mean={s.mean():.5f} | std={s.std():.5f} | "
            f"min={s.min():.5f} | max={s.max():.5f}"
        )

    split_df = pd.concat(split_imp_list, axis=1)
    perm_df = pd.concat(perm_imp_list, axis=1)

    importance_df = pd.DataFrame(
        {
            "split_imp_mean": split_df.mean(axis=1),
            "split_imp_std": split_df.std(axis=1),
            "perm_imp_mean": perm_df.mean(axis=1),
            "perm_imp_std": perm_df.std(axis=1),
        }
    ).sort_values("perm_imp_mean", ascending=False)

    print(
        f"\n=== {len(random_states)}개 시드 평균 Feature Importance (Permutation 기준 내림차순) ==="
    )
    print(importance_df.round(5).to_string())

    total_run_sec = time.perf_counter() - run_start
    print("\n=== 태스크별 누적 소요 시간 요약 ===")
    print(f"train 로딩        : {_format_sec(load_sec)}")
    for col, label in [
        ("sample_sec", "층화추출 합계   "),
        ("feature_sec", "피처 생성 합계  "),
        ("tuning_sec", "튜닝 합계       "),
        ("eval_imp_sec", "평가·중요도 합계"),
    ]:
        sec_sum = float(metrics_df[col].sum())
        sec_mean = float(metrics_df[col].mean())
        print(
            f"{label} : {_format_sec(sec_sum)} "
            f"(시드당 평균 {_format_sec(sec_mean)})"
        )
    print(f"전체 실행 시간    : {_format_sec(total_run_sec)}")

    return metrics_df, importance_df


if __name__ == "__main__":
    summary_df, feat_imp_df = run_repeated_sampling_check(
        random_states=[1225],
        sample_size=150_000,
        n_iter=5,
        search_scoring="neg_log_loss",
        save_csv=True,
        output_dir=".",
    )
    print("\n[시드별 성능 및 소요 시간 요약 테이블]")
    print(
        summary_df[
            [
                "random_state",
                "log_loss",
                "roc_auc",
                "f1_at_0.5",
                "f1_best_th",
                "feature_sec",
                "tuning_sec",
                "eval_imp_sec",
                "seed_total_sec",
            ]
        ].to_string(index=False)
    )