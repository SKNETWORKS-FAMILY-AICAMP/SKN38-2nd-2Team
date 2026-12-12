"""공통 설정: 평가 기준 · 데이터 경로 · 결과 폴더"""
import os
import warnings
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", message=".*encountered in matmul")

RANDOM_STATE = 42
CV = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
TUNE_METRIC = "pr_auc"           # 튜닝 기준: pr_auc(최대화) / log_loss(최소화)
RECALL_TARGET = 0.75             # 임계값: OOF Recall ≥ 0.75 중 최대값
METRICS = ["log_loss", "pr_auc", "recall", "precision", "f1", "roc_auc", "accuracy"]  # 표시 순서

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_DATA = "train_set.csv"  # 기준일 2017-01-31 (--data 또는 KKBOX_DATA로 변경)
SPLIT_FILE = DATA_DIR / "split_ids.csv"  # 공통 분할 (msno, set)
ID_COL, TARGET, SPLIT_COL = "msno", "is_churn", "set"
TEST_SIZE = 0.3  # 분할 파일 없을 때 test 비율
CAT_COLS = ["city", "registered_via", "last_pay_method", "gender"]  # 범주 변수
LEAK_COLS = ["days_to_expire"]  # 포함 시 중단

N_TRIALS = 30  # Optuna 시도 수
TUNE_SAMPLE_N = 200_000  # 튜닝 표본 (None = 전체)
DRY_N = 20_000  # --dry 회원 수
SHAP_SAMPLE_N = 5000
N_JOBS = -1


def use_data(name):
    """변수 파일 지정 → 결과 폴더 results/{파일명}/"""
    global FEATURE_FILE, RESULTS, SCORE_DIR, FINAL_DIR, FIG_DIR, ERR_DIR, PRED_DIR, MODEL_DIR
    FEATURE_FILE = DATA_DIR / name
    RESULTS = ROOT / "results" / FEATURE_FILE.stem
    SCORE_DIR = RESULTS / "1_scores"  # 실험별 점수
    FINAL_DIR = RESULTS / "3_final"  # 최종 모델
    FIG_DIR = RESULTS / "4_figures"  # SHAP
    ERR_DIR = RESULTS / "5_errors"  # 오분류
    PRED_DIR = RESULTS / "_preds"  # 예측 확률 (git 제외)
    MODEL_DIR = RESULTS / "_models"  # 모델 파일 (git 제외)
    for d in (SCORE_DIR, FIG_DIR, ERR_DIR, PRED_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


use_data(os.getenv("KKBOX_DATA", DEFAULT_DATA))


def parser():
    """공통 실행 옵션: --data 파일명, --dry"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="data/ 안의 변수 파일명 (예: train_set.csv)")
    ap.add_argument("--dry", action="store_true", help="리허설 (소량, *_dry 저장)")
    return ap


def parse(ap):
    a = ap.parse_args()
    if a.data:
        use_data(a.data)
    return a
