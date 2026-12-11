"""평가 지표·임계값 (전 모델 공통 채점 기준, 수정 금지)

표시 순서 = C.METRICS (Kaggle 공식 → 우리 주 지표 → 보조)
log_loss   확률 자체의 정확도 (낮을수록 좋음) ← Kaggle 공식 지표 · 외부 비교용, 동률일 때 판단
pr_auc     이탈 클래스 기준 순위 능력        ← 튜닝·모델 비교 기준 (불균형 데이터에 적합)
recall     실제 이탈자 중 맞춘 비율          ← 목표 0.80 (놓치는 이탈자 최소화)
precision  이탈 예측 중 실제 이탈 비율        ← Recall 0.80일 때 높을수록 헛경보 적음
f1         recall·precision 조화평균
roc_auc    순위 능력 (불균형에 둔감 → 참고)
accuracy   전체 정답 비율 (불균형이라 높게 나옴 → 참고만)
※ recall·precision·f1·accuracy = 임계값에 따라 변함 / roc_auc·pr_auc·log_loss = 확률만으로 계산

threshold_at_recall  Recall ≥ RECALL_TARGET 중 최대 임계값 (OOF로 결정)
threshold_max_f1     F1 최대 임계값 (참고)
threshold_table      임계값별 recall·precision·f1 표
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
