"""평가 지표 · 임계값

- log_loss: 확률 정확도 (Kaggle 공식 지표)
- pr_auc: 이탈 클래스 순위 능력 (튜닝 · 모델 선정 기준)
- recall · precision · f1 · accuracy: 임계값 적용 후 지표
- roc_auc: 순위 능력 (참고)
- threshold_at_recall: OOF Recall ≥ RECALL_TARGET 중 최대 임계값
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, log_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from common import config as C


def scores(y, p, thr):
    pred = (np.asarray(p) >= thr).astype(int)
    s = {"log_loss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)), "pr_auc": average_precision_score(y, p),
         "recall": recall_score(y, pred), "precision": precision_score(y, pred, zero_division=0), "f1": f1_score(y, pred),
         "roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, pred)}
    return {**{k: s[k] for k in C.METRICS}, "threshold": float(thr)}


def threshold_at_recall(y, p, target=C.RECALL_TARGET):
    _, rec, thr = precision_recall_curve(y, p)
    return float(thr[np.where(rec[:-1] >= target)[0][-1]])


def threshold_max_f1(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def threshold_table(y, p, thresholds=np.round(np.arange(0.05, 0.96, 0.05), 2)):
    return pd.DataFrame([{k: scores(y, p, t)[k] for k in ("threshold", "recall", "precision", "f1")} for t in thresholds])


def fmt(s):
    return " | ".join(f"{k} {v:.4f}" for k, v in s.items())
