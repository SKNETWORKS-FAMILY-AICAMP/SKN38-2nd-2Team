"""팀 공통 설정 (수정 금지)"""
import os
import warnings
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", message=".*encountered in matmul")  # macOS numpy 2.0 오경고

# ── 팀 공통 기준 ──────────────────────────────
RANDOM_STATE = 42
CV = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
TUNE_METRIC = "pr_auc"           # 튜닝 기준: "pr_auc"(최대화, 기본) / "log_loss"(최소화, Kaggle 공식)
RECALL_TARGET = 0.80             # 임계값: OOF Recall ≥ 0.80 중 최대값
METRICS = ["log_loss", "pr_auc", "recall", "precision", "f1", "roc_auc", "accuracy"]  # 표시 순서: Kaggle 공식 → 우리 주 지표 → 보조 (근거: experiments/xgb/metric_rationale.md)

# ── 데이터 ───────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_DATA = "sample_set.csv"         # 기본 변수 파일 (--data sample_set.csv 또는 환경변수 KKBOX_DATA로 변경)
SPLIT_FILE = DATA_DIR / "split_ids.csv"  # 공통 분할 파일 (msno, set) — 있으면 우선 사용
ID_COL, TARGET, SPLIT_COL = "msno", "is_churn", "set"
TEST_SIZE = 0.3   # 분할 파일 없을 때 test 비율 (층화 70/30)
CAT_COLS = ["city", "registered_via", "last_pay_method", "gender"]  # 숫자형 범주 변수 (있는 것만 사용)
LEAK_COLS = ["days_to_expire"]                                     # 있으면 중단

# ── 실행 크기 ────────────────────────────────
N_TRIALS = 30            # Optuna 시도 수
TUNE_SAMPLE_N = 200_000  # 튜닝용 train 표본 (None = 전체)
DRY_N = 20_000           # --dry 리허설 회원 수
SHAP_SAMPLE_N = 5000
N_JOBS = -1


def use_data(name):
    """변수 파일 지정 → 결과 폴더 results/{파일명}/"""
    global FEATURE_FILE, RESULTS, SCORE_DIR, FINAL_DIR, FIG_DIR, ERR_DIR, PRED_DIR, MODEL_DIR
    FEATURE_FILE = DATA_DIR / name
    RESULTS = ROOT / "results" / FEATURE_FILE.stem
    SCORE_DIR = RESULTS / "1_scores"   # 실험별 점수 json   (0_data_check.csv, 2_compare_*.csv 는 RESULTS 바로 아래)
    FINAL_DIR = RESULTS / "3_final"    # 최종 모델 결과
    FIG_DIR = RESULTS / "4_figures"    # SHAP 그림·표
    ERR_DIR = RESULTS / "5_errors"     # FN·FP 오분류 분석
    PRED_DIR = RESULTS / "_preds"      # 내부용 예측 확률 (git 제외)
    MODEL_DIR = RESULTS / "_models"    # 내부용 모델 파일 (git 제외)
    for d in (SCORE_DIR, FIG_DIR, ERR_DIR, PRED_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


use_data(os.getenv("KKBOX_DATA", DEFAULT_DATA))


def parser():
    """공통 실행 옵션: --data 파일명, --dry"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="data/ 안의 변수 파일명 (예: sample_set.csv)")
    ap.add_argument("--dry", action="store_true", help="리허설 (소량, *_dry 저장)")
    return ap


def parse(ap):
    a = ap.parse_args()
    if a.data:
        use_data(a.data)
    return a
