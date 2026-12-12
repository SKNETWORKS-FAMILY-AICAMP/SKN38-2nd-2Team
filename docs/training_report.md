# 2. 인공지능 학습 결과서

**목적:** 전처리된 데이터로 여러 모델을 학습하고, 같은 평가 기준으로 성능을 비교해 최적 모델을 선정한 과정 기록
**전체 흐름:** 모델링 목표·평가 기준 → 베이스라인 → 모델별 학습·튜닝 → 불균형 대응 실험 → 성능 비교·과적합 검증 → 최종 모델 선정·테스트 → 활용 방안·결론
**담당:** 모델별 담당자 (XGBoost·RF 예준 / 로지스틱 기현 / LightGBM·CatBoost 지훈) · 최종 취합·선정: 통합 담당자

> **그림·표 만드는 법:** [reports/4_model_training.ipynb](../reports/4_model_training.ipynb) 실행 → `reports/figures/t*_*.png·csv` 자동 저장 (약 30초)
> - 이 노트북은 `results/train_set/1_scores/*.json`의 실험을 **자동으로 모두 읽음** → 새 실험을 돌린 뒤 다시 실행하면 비교표·그림에 자동 반영
> - 본문 수치 출처: 노트북 출력, `results/train_set/1_scores/*.json`, `3_final/final_report.json`
>
> **표기:** 🔎 = 팀 결정 필요 / 📎 = 근거 문서·논문

## 요약

| 항목 | 내용 |
|---|---|
| 문제 | 2017년 2월 구독 만료 회원의 30일 내 재구독 여부 → **이진 분류** (이탈 = 1, 이탈률 6.6%) |
| 데이터 | `train_set.csv` · 10만 명 × 22개 변수 · 기준일 2017-01-31 · train 70,000 / test 30,000 (층화 7:3, 고정 분할) |
| 검증 | train 안 **StratifiedKFold 5-fold OOF** (seed 42, 전 모델 동일 fold) · test는 최종 1회만 |
| 지표 | 표시: Log Loss(Kaggle 공식) → **PR-AUC(선정 기준)** → Recall·Precision·F1 → ROC-AUC·Accuracy |
| 임계값 | OOF Recall ≥ 0.75를 만족하는 가장 높은 임계값 (catboost_tuned: 0.103) |
| 최종 모델 | **catboost_tuned** — TEST Recall 0.765 · Precision 0.340 · PR-AUC 0.529 · Log Loss 0.155 |
| 비교 | 5개 계열 × base·tuned = 10개 실험. 트리 4개 계열은 PR-AUC 0.530~0.536으로 동률 범위 → Log Loss로 CatBoost 선정 |
| 불균형 대응 | 원본 비율 유지 (Class Weight·언더샘플링 모두 PR-AUC·Log Loss 악화 → 실험 근거로 미채택) |
| Kaggle | 같은 모델로 4월 만료 회원 907,471명 제출 → Log Loss **Private 0.1102 · Public 0.1116** |

---

## 2-1. 모델링 목표 및 평가 기준

<details>
<summary><b>체크리스트</b> (15/15 · 후보 모델 5/5 · 지표 11/11 · 주의사항 5/5)</summary>

- [x] 모델링 목적 및 해결하려는 문제 작성
- [x] 입력 변수(X) 구성 확인
- [x] 타깃 변수(y) 구성 확인
- [x] 분류 문제의 유형 및 예측 대상 설명
- [x] 후보 모델 선정
- [x] 각 모델의 선정 이유 및 특징 정리
- [x] 학습 데이터와 검증 데이터 구성 확인
- [x] 테스트 데이터 구성 및 사용 원칙 확인
- [x] 데이터 분리 방식 및 기준 기록
- [x] 교차 검증(Cross Validation) 적용 여부 확인
- [x] 평가 지표 선정
- [x] 각 평가 지표의 의미 및 계산 방식 이해
- [x] 평가 지표별 선정 이유 작성
- [x] 공식 대회 평가 기준과 비즈니스 평가 기준 구분
- [x] 최종 모델 선정에 사용할 핵심 지표 결정

**후보 모델**
- [x] Logistic Regression
- [x] Random Forest
- [x] XGBoost
- [x] LightGBM
- [x] CatBoost

**평가 지표 및 기준**
- [x] Log Loss / PR-AUC / Recall / Precision / F1 / ROC-AUC / Accuracy 의미·계산 방식 (7개)
- [x] 각 지표의 최적화 방향 확인
- [x] 임계값에 따라 달라지는 지표 구분
- [x] 확률 기반 지표와 임계값 기반 지표 구분
- [x] 공식 대회 평가 지표와 비즈니스 목표의 차이 기록

**평가 기준 설정 시 주의사항**
- [x] 공식 Kaggle 평가 기준(Log Loss) 확인
- [x] 비즈니스 관점에서 Recall을 중요하게 보는 이유 작성
- [x] PR-AUC를 활용하는 이유 작성
- [x] Optuna 최적화에 사용할 주 평가 지표 결정
- [x] 모델별 동일한 평가 지표 적용 여부 확인

</details>

<details>
<summary><b>목적 · 문제 정의 · X / y</b></summary>

<br>

- **모델링 목적:** 구독 만료를 앞둔 회원 중 **재구독하지 않을(이탈) 회원을 미리 찾아** 리텐션 조치(쿠폰·안내) 대상 선정
- **문제 유형:** 지도학습 **이진 분류** — 출력은 회원별 이탈 확률 p ∈ [0, 1], 임계값 이상이면 "이탈 위험"
- **예측 대상:** 2017년 2월 구독 만료 회원 (Kaggle WSDM KKBox v1 train)
- **타깃 y (`is_churn`):** 만료 후 30일 안에 새 유효 결제가 없으면 1 (이탈), 있으면 0
  - 분포: 이탈 6.6% / 유지 93.4% (유지:이탈 = **14.16 : 1**) → 불균형 데이터
- **입력 X (22개, 2017-01-31까지 기록만 집계 = 공식 라벨 코드 기준일):**

| 묶음 | 변수 | 개수 |
|---|---|---|
| 결제·구독 | `last_plan_days` `cancel_ratio` `last_ok_renew` `daily_plan_price` `is_discounted` `tx_cnt` | 6 |
| 회원 정보 | `tenure_days` `registered_via`(범주) `city`(범주) | 3 |
| 청취 기간 집계 | `secs_7d/14d/30d_sum·mean` `secs_trend_14d` `monthly_total_sec_mean` | 8 |
| 청취 행동 | `days_since_last_log` `ration_almost` `ratio_25` `unique_mean` `total_day` | 5 |

- 변수 생성·결측 처리·누수 수정 근거: [전처리 결과서](preprocessing_report.md) 1-4 ~ 1-6

</details>

<details>
<summary><b>후보 모델 · 선정 이유</b></summary>

<br>

- **선정 원칙:** 정형(표) 데이터에서 검증된 계열을 **선형 1 + 배깅 1 + 부스팅 3**으로 구성 → 성능 차이가 "데이터 탓인지 모델 탓인지" 구분 가능
  - 📎 정형 데이터에서는 트리 앙상블이 딥러닝보다 대체로 우수 (Grinsztajn et al., 2022; Shwartz-Ziv & Armon, 2022) → 딥러닝은 참고 실험(MLP)만 수행

| 모델 | 계열 | 선정 이유 및 특징 | 담당 |
|---|---|---|---|
| Logistic Regression | 선형 | 기준 모델. 계수로 변수 방향 해석 가능. 트리 모델 대비 성능 차이 = 비선형·상호작용의 가치 | 기현 |
| Random Forest | 배깅 (Breiman, 2001) | 나무 여러 개의 평균 → 분산 감소, 과적합에 강함. 튜닝 민감도 낮음 | 예준 |
| XGBoost | 부스팅 (Chen & Guestrin, 2016) | 이전 나무의 오차를 순차 보정 + L2 규제. 정형 데이터 대회 표준 | 예준 |
| LightGBM | 부스팅 (Ke et al., 2017) | 히스토그램·leaf-wise 성장 → 대용량에서 빠름 | 지훈 |
| CatBoost | 부스팅 (Prokhorenkova et al., 2018) | 범주 변수를 순서 기반 타깃 통계로 처리 · 대칭 트리로 과적합에 강함 | 지훈 |

- **참고 실험 — MLP** (`experiments/mlp/`): 은닉층 3가지 구성 OOF PR-AUC 0.507~0.514 → 트리 모델(0.530~0.536)보다 낮아 후보 제외

</details>

<details>
<summary><b>데이터 분리 · 교차 검증 · test 사용 원칙</b></summary>

<br>

| 구분 | 구성 | 용도 |
|---|---|---|
| train | 70,000명 (이탈 4,618명, 6.597%) | 학습 · 5-fold OOF 검증 · 튜닝 · 임계값 결정 |
| test | 30,000명 (이탈 1,979명, 6.597%) | **최종 모델 확정 후 1회 채점만** |

- **분리 방식:** 이탈 여부 기준 층화 7:3, `random_state=42` → `data/train_set_split.csv`로 **파일 고정** (팀원·재실행 간 동일 분할)
- **교차 검증:** `StratifiedKFold(5, shuffle=True, random_state=42)` — 전 모델 **같은 fold** 사용 (`common/config.py`)
  - OOF(out-of-fold) 예측: 각 회원은 자기가 학습에 안 쓰인 fold의 모델로만 예측됨 → train 7만 명 전체에 대한 "처음 보는 데이터" 성능
  - 5-fold 근거: 이탈자 4,618명 → fold당 검증 이탈자 약 920명으로 PR-AUC 추정 안정 / 10-fold 대비 학습 시간 절반 (📎 Kohavi, 1995: 5~10-fold가 편향·분산 균형)
- **test 사용 원칙:** 튜닝·모델 선택·임계값 결정에 test 미사용 → 모두 OOF로 결정 후 test는 확인만
  - 📎 같은 데이터로 선택과 평가를 함께 하면 성능이 낙관적으로 편향 (Cawley & Talbot, 2010; Varma & Simon, 2006)
- **누수 방지:** 전처리(스케일링·대치·범주 변환)는 모델 Pipeline 안 → fold마다 학습 부분에만 fit (`common/train.py`)

</details>

<details>
<summary><b>평가 지표 — 의미 · 계산 · 방향 · 유형</b></summary>

<br>

| 순서 | 지표 | 정의·계산 | 좋은 방향 | 유형 | 역할 |
|---|---|---|---|---|---|
| 1 | **Log Loss** | −(1/N)Σ[y·log p + (1−y)·log(1−p)] — 확률이 정답과 얼마나 가까운가 | ↓ | 확률 기반 | **Kaggle 공식** · 동률 시 판단 |
| 2 | **PR-AUC** | Precision-Recall 곡선 아래 면적 (sklearn average precision) — 모든 임계값에서 이탈자 탐지 성능 | ↑ | 순위 기반 | **모델 선정 · Optuna 튜닝 기준** |
| 3 | Recall | TP / (TP + FN) — 실제 이탈자 중 잡은 비율 | ↑ | 임계값 기반 | 운영 목표 (0.75 고정) |
| 4 | Precision | TP / (TP + FP) — 이탈 예측 회원 중 실제 이탈자 비율 | ↑ | 임계값 기반 | 연락 효율 (Recall 0.75에서 비교) |
| 5 | F1 | 2PR / (P + R) — Precision·Recall 조화평균 | ↑ | 임계값 기반 | 균형 참고 |
| 6 | ROC-AUC | TPR-FPR 곡선 아래 면적 — 이탈자가 유지자보다 높은 점수를 받을 확률 | ↑ | 순위 기반 | 참고 (불균형에서 낙관적) |
| 7 | Accuracy | (TP + TN) / N | ↑ | 임계값 기반 | 참고만 (전부 "유지"로 찍어도 0.934) |

- **확률 기반 vs 임계값 기반**
  - 확률·순위 기반(Log Loss, PR-AUC, ROC-AUC): 임계값과 무관 → 모델 자체 비교에 사용
  - 임계값 기반(Recall, Precision, F1, Accuracy): 임계값에 따라 변함 → **같은 규칙(Recall 0.75)으로 맞춘 뒤** 비교
- **PR-AUC 읽는 법:** 무작위로 찍으면 이탈률(0.066)과 같음 → 최종 0.529는 무작위의 **8배**
- **지표 표시 순서 근거:** Kaggle 공식 지표를 맨 앞에 두되, 선정 기준은 PR-AUC → [metric_rationale.md](../reports/metric_rationale.md) 1절

</details>

<details>
<summary><b>공식 대회 기준 vs 비즈니스 기준 · 핵심 지표 결정 근거</b></summary>

<br>

| 구분 | Kaggle 대회 | 우리 프로젝트 |
|---|---|---|
| 목표 | 확률을 정확히 맞히기 | 이탈자를 놓치지 않고 연락 대상 고르기 |
| 지표 | Log Loss | PR-AUC (선정) + Recall 0.75 지점의 Precision (운영) |
| 라벨·데이터 | v2 라벨, 4월 만료 회원 예측 (이탈률 약 3%) | v1 라벨, 10만 명 표본 (이탈률 6.6%) |
| 결론 | — | 이탈률이 달라 **같은 모델이라도 Log Loss 숫자가 다름** (대회 0.110 vs 내부 0.155) → Log Loss는 1순위로 표시하되 참고 |

- **Recall을 중요하게 보는 이유**
  - 놓친 이탈자(FN) 1명 = 구독 매출 손실 / 헛걸음(FP) 1명 = 쿠폰·안내 비용 → 일반적으로 FN 비용이 더 큼 (📎 Verbeke et al., 2012: 이탈 예측의 이익 기반 평가)
  - **Recall 0.75 근거 (실험):** 임계값 0.10 아래로 내려가면 추가로 연락하는 회원의 실제 이탈률이 7.7%로 **전체 평균(6.6%) 수준** → 무작위 연락과 같은 효율 / F2 최적점(0.74)과 거의 일치 → [metric_rationale.md](../reports/metric_rationale.md) 2절
- **PR-AUC를 선정 기준으로 쓰는 이유**
  - 이탈 6.6%의 불균형에서 ROC-AUC는 다수 클래스(TN) 덕분에 모든 트리 모델이 0.88~0.89로 붙어 변별력 낮음 → PR-AUC는 소수 클래스 성능에 집중 (📎 Saito & Rehmsmeier, 2015; Davis & Goadrich, 2006)
  - 임계값과 무관 → 모델마다 임계값이 달라도 공정 비교
  - Log Loss는 Class Weight만 줘도 크게 나빠짐(아래 2-4 실험: 0.160 → 0.276) → 가중을 쓴 모델이 순위 성능과 무관하게 불리해져 선정 기준으로 부적합
- **Optuna 주 지표:** `TUNE_METRIC = "pr_auc"` (최대화) — 선정 기준과 같은 지표로 튜닝해야 튜닝 결과가 선정에 그대로 연결
- **동일 지표 적용:** 모든 모델이 `common/evaluate.py`의 `scores()` 하나로 채점 → 계산 방식 차이 없음

</details>

---

## 2-2. 베이스라인 모델 학습

<details>
<summary><b>체크리스트</b> (8/8)</summary>

- [x] 베이스라인 모델 선정 이유 작성
- [x] 초기 하이퍼파라미터 설정
- [x] 기본 모델 학습 실행
- [x] 학습 및 검증 데이터 구성 확인
- [x] 기본 모델 예측 확률 생성
- [x] 기본 Log Loss / PR-AUC / Recall / Precision / F1 / ROC-AUC / Accuracy 측정 (7개)
- [x] 베이스라인 성능 결과 기록
- [x] 베이스라인 모델의 한계 분석

</details>

<details>
<summary><b>베이스라인 정의 · 선정 이유</b></summary>

<br>

- **베이스라인 = 3단계 기준점**
  1. **사전확률(상수) 모델:** 모든 회원에게 train 이탈률 0.066 예측 → "아무것도 안 배운" 하한
  2. **단일 변수 규칙:** 단독 AUC 1위 `last_ok_renew`(마지막 결제가 자동 갱신 · 해지 아님) 하나로 순위 → "규칙 하나로 얼마나 되나"
  3. **모델별 기본 설정(base):** 각 라이브러리 권장값 근처의 고정 하이퍼파라미터, 튜닝 없음 → 튜닝·불균형 대응의 비교 기준
- **이유:** 1·2를 넘지 못하면 모델이 의미 없음 / 3은 이후 개선폭(Tuned − Base) 측정용

</details>

<details>
<summary><b>초기 하이퍼파라미터 (base)</b></summary>

<br>

| 모델 | 초기 설정 | 설정 근거 |
|---|---|---|
| XGBoost | `n_estimators 500` `learning_rate 0.05` `max_depth 6` `min_child_weight 1` `subsample 1.0` `colsample_bytree 1.0` `reg_lambda 1` `scale_pos_weight 1` `tree_method hist` | 라이브러리 기본 깊이 6 + 낮은 학습률·충분한 트리 수 |
| Random Forest | `n_estimators 300` `max_depth 16` `min_samples_leaf 20` `max_features sqrt` `max_samples 0.3` `class_weight None` | 잎 최소 20명으로 과적합 억제 · 행 30% 샘플링으로 속도 확보 |
| Logistic | `C 0.1` `penalty l1` + 숫자형 signed log → 중앙값 대치·결측 표시 → 표준화 / 범주형 원핫 | 치우친 청취량 분포를 로그로 완화 · L1으로 불필요 변수 계수 0 |
| LightGBM | `n_estimators 500` `learning_rate 0.021` `num_leaves 25` `min_child_samples 13` `subsample 0.86` `colsample_bytree 0.94` `reg_lambda 0.0067` | 기본보다 작은 잎 25 + 낮은 학습률 + 행·열 샘플링 |
| CatBoost | `iterations 600` `learning_rate 0.020` `depth 6` `l2_leaf_reg 1.03` · `city`·`registered_via` 범주 지정 | 대칭 트리(깊이 6) + 낮은 학습률 |

</details>

<details>
<summary><b>베이스라인 결과 (train OOF, 70,000명)</b></summary>

<br>

| 기준 | Log Loss ↓ | PR-AUC ↑ | Recall | Precision | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|---|---|
| 사전확률 (상수) | 0.2431 | 0.0660 | — | — | — | 0.5000 | — |
| 단일 변수 규칙 (`last_ok_renew`) | — | 0.4245 | — | — | — | 0.8474 | — |
| **catboost_base** | **0.1554** | **0.5349** | 0.7501 | 0.3411 | 0.4690 | 0.8882 | 0.8879 |
| lgbm_base | 0.1556 | 0.5304 | 0.7501 | 0.3457 | 0.4733 | 0.8887 | 0.8898 |
| rf_base | 0.1593 | 0.5179 | 0.7501 | 0.3347 | 0.4628 | 0.8839 | 0.8851 |
| xgb_base | 0.1599 | 0.5153 | 0.7501 | 0.3236 | 0.4522 | 0.8822 | 0.8801 |
| logreg_base | 0.1638 | 0.4883 | 0.7501 | 0.3265 | 0.4550 | 0.8641 | 0.8814 |

출처: `reports/figures/t2_baseline.csv`, `results/train_set/1_scores/*_base.json`

- **해석**
  - 사전확률 대비 Log Loss **−36%** (0.243 → 0.155) → 모델이 확률 정보를 학습
  - 단일 변수 규칙 대비 PR-AUC **+0.11** (0.424 → 0.535) → 나머지 21개 변수의 추가 기여 확인
- **베이스라인 한계**
  - 단일 변수 하나로 PR-AUC 0.42 → 성능의 상당 부분이 `last_ok_renew`(자동 갱신 상태)에서 나옴
  - xgb_base는 트리 수 과다 (학습 곡선 valid 최저 83번째 트리, 2-5)
  - Recall 0.75 고정 시 Precision 0.32~0.34 → 연락 3명 중 1명이 실제 이탈자

</details>

---

## 2-3. 모델별 학습 및 튜닝

<details>
<summary><b>체크리스트</b> (11/11)</summary>

- [x] 모델별 기본 학습 코드 작성 (`models/xgb.py` `rf.py` `logreg.py` `lgbm.py` `cat.py`)
- [x] 모델별 기본 하이퍼파라미터 설정
- [x] 모델별 하이퍼파라미터 탐색 범위 설정
- [x] 모델별 학습 및 검증 실행
- [x] 모델별 Optuna 적용 여부 결정 (전 모델 적용)
- [x] Optuna 목적 함수 및 최적화 지표 확인
- [x] 최적 하이퍼파라미터 탐색 실행
- [x] 최적 Trial 및 점수 기록
- [x] 튜닝 전후 성능 비교
- [x] 모델별 과적합 여부 확인 (2-5)
- [x] 최종 모델별 실험 결과 정리

</details>

<details>
<summary><b>공통 학습 절차 · Optuna 설정</b></summary>

<br>

- **절차 (전 모델 동일, `common/train.py`)**
  1. `tune`: Optuna로 train 5-fold CV PR-AUC 최대화
  2. `finish`: 최적 설정으로 5-fold OOF 예측 → OOF로 임계값 결정 → train 전체로 재학습 → test 1회 채점
  3. `save`: 점수 json · OOF/test 예측 · 모델 파일 저장 → `analysis/compare.py`가 자동 취합

| 항목 | 값 | 근거 |
|---|---|---|
| 목적 함수 | 5-fold CV 평균 PR-AUC (최대화) | 선정 기준과 동일 지표 |
| 샘플러 | TPE, seed 42 | 📎 Bergstra et al., 2011 — 이전 결과로 유망 구간 집중 탐색, 무작위 탐색보다 효율적. seed 고정으로 재현 |
| Trial 수 | 30 | 연속 파라미터 4~8개 기준 실행 시간 내 수렴 확인 가능한 수준 |
| 가지치기 | MedianPruner (처음 5 trial 제외, fold 1 이후) | 📎 Akiba et al., 2019 — 중간 fold 점수가 중앙값 미만이면 조기 중단 → 시간 절약 |
| 기준점 | base 설정을 trial 0으로 강제 삽입 | 튜닝 결과가 CV에서 base보다 나빠질 수 없음 보장 |

</details>

<details>
<summary><b>모델별 탐색 범위 · 최적 파라미터</b></summary>

<br>

| 모델 | 탐색 범위 | 최적 (30 trial) |
|---|---|---|
| XGBoost | `n_estimators` 200~1500 · `learning_rate` 0.02~0.2 (log) · `max_depth` 3~10 · `min_child_weight` 1~100 (log) · `subsample` 0.5~1.0 · `colsample_bytree` 0.4~1.0 · `reg_lambda` 1e-3~10 (log) · `scale_pos_weight` 1~10 | 200 · 0.026 · 6 · 6.8 · 0.67 · 0.87 · 0.058 · 1.36 |
| Random Forest | `n_estimators` 200~600 · `max_depth` 8~30 · `min_samples_leaf` 5~200 (log) · `max_features` {sqrt, 0.3, 0.5} · `max_samples` 0.1~0.5 · `class_weight` {None, balanced_subsample} | 600 · 9 · 10 · 0.5 · 0.49 · None |
| Logistic | `C` 1e-3~10 (log) · `class_weight` {None, balanced} | 0.43 · None |
| LightGBM | `n_estimators` 200~1500 · `learning_rate` 0.02~0.2 (log) · `num_leaves` 15~255 (log) · `min_child_samples` 10~500 (log) · `subsample` 0.5~1.0 · `colsample_bytree` 0.4~1.0 · `reg_lambda` 1e-3~10 (log) · `scale_pos_weight` 1~10 | 200 · 0.029 · 15 · 12 · 0.76 · 0.81 · 0.006 · 1.65 |
| **CatBoost** | `iterations` 300~1500 · `learning_rate` 0.02~0.2 (log) · `depth` 4~8 · `l2_leaf_reg` 1~15 (log) | **800 · 0.022 · 6 · 1.16** |

- **범위 설정 근거**
  - 학습률·규제·최소 잎 크기는 **로그 스케일** → 0.01과 0.1의 차이가 1과 1.1보다 중요
  - `scale_pos_weight`·`class_weight` 포함 → 불균형 대응도 튜닝이 직접 판단 (2-4 실험과 교차 확인). 대부분 None·1 근처를 선택, LightGBM만 1.65를 골라 Log Loss가 0.161로 나빠짐 (순위는 그대로)
  - 공통 경향: 트리 수는 적게(200~800), 학습률은 낮게(0.02~0.03) → 데이터 신호가 약해 깊게 오래 학습하면 과적합

</details>

<details>
<summary><b>모델별 성능 기록표 (OOF · Recall 0.75 임계값)</b></summary>

<br>

| 모델 | 실험 | Log Loss ↓ | PR-AUC ↑ | fold 표준편차 | Precision | F1 | 학습(초) |
|---|---|---|---|---|---|---|---|
| Logistic | Baseline | 0.1638 | 0.4883 | 0.0234 | 0.3265 | 0.4550 | 13.8 |
| Logistic | Tuned | 0.1637 | 0.4876 | 0.0230 | 0.3277 | 0.4561 | 18.2 |
| Random Forest | Baseline | 0.1593 | 0.5179 | 0.0252 | 0.3347 | 0.4628 | 8.8 |
| Random Forest | Tuned | 0.1562 | 0.5298 | 0.0236 | 0.3400 | 0.4679 | 58.4 |
| XGBoost | Baseline | 0.1599 | 0.5153 | 0.0225 | 0.3236 | 0.4522 | 5.3 |
| XGBoost | Tuned | 0.1573 | 0.5337 | 0.0217 | 0.3445 | 0.4721 | **2.3** |
| LightGBM | Baseline | 0.1556 | 0.5304 | 0.0229 | **0.3457** | **0.4733** | 12.1 |
| LightGBM | Tuned | 0.1612 | 0.5311 | 0.0228 | 0.3454 | 0.4730 | 3.3 |
| CatBoost | Baseline | 0.1554 | 0.5349 | 0.0213 | 0.3411 | 0.4690 | 31.6 |
| **CatBoost** | **Tuned** | **0.1550** | **0.5355** | 0.0214 | 0.3438 | 0.4715 | 41.3 |

- Recall은 임계값 규칙으로 전부 0.750에 맞춘 값 → 모델 간 차이는 **Precision·F1**에서 비교
- **튜닝 효과:** XGBoost +0.018 · RF +0.012 · LightGBM +0.001 · CatBoost +0.001 · 로지스틱 0 → 기본 설정이 약했던 모델만 크게 오르고, 상위 모델은 **0.53~0.54에서 수렴** (데이터 정보량의 한계)

</details>

---

## 2-4. 데이터 불균형 대응 실험

<details>
<summary><b>체크리스트</b> (13/13 · 주의사항 4/4)</summary>

- [x] 전체 타깃 클래스 비율 확인
- [x] 이탈 고객과 유지 고객의 비율 계산
- [x] 클래스 불균형이 모델에 미치는 영향 분석
- [x] 불균형 대응 방법 조사
- [x] Class Weight 적용 가능성 검토
- [x] 언더샘플링 적용 가능성 검토
- [x] 오버샘플링 적용 가능성 검토
- [x] 원본 데이터 기준 모델 학습
- [x] Class Weight 적용 모델 학습
- [x] Sampling 적용 모델 학습
- [x] 적용 전후 Log Loss / PR-AUC / Recall / Precision·F1 비교
- [x] 최종 불균형 대응 방식 선정
- [x] 선정 근거 및 한계 기록

**주의사항**
- [x] 샘플링은 학습 데이터에만 적용
- [x] 검증 및 테스트 데이터의 원래 클래스 비율 유지
- [x] 교차 검증 시 각 학습 fold 내부에서만 샘플링
- [x] 샘플링으로 인한 예측 확률 변화 확인

</details>

<details>
<summary><b>클래스 비율 · 영향 · 방법 검토</b></summary>

<br>

- **비율:** train 이탈 4,618명 (6.6%) / 유지 65,382명 → **유지:이탈 = 14.16 : 1**
- **불균형의 영향**
  - 정확도 함정: 전부 "유지"로 예측해도 Accuracy 0.934 → Accuracy로는 평가 불가
  - 기본 임계값 0.5 부적합: 확률이 대부분 0.5 아래 → 0.5로 자르면 이탈자 대부분을 놓침 → **임계값을 OOF로 따로 정함** (0.103)
- **방법 검토**

| 방법 | 원리 | 검토 결과 |
|---|---|---|
| Class Weight | 이탈자 오차에 가중 (xgb `scale_pos_weight`, rf·logreg `class_weight`) | 실험 B |
| 언더샘플링 | 학습 fold의 유지 회원을 무작위로 줄임 | 실험 C |
| 오버샘플링 (SMOTE 등) | 이탈자를 복제·합성 | **실험 제외** — ① 트리 부스팅에서 SMOTE는 Class Weight와 효과가 비슷하고 확률 보정을 깨뜨림 (📎 van den Goorbergh et al., 2022) ② 범주형(`city` 등) 보간값이 의미 없음 |
| 임계값 조정 | 학습은 그대로, 판정 기준만 이동 | **채택** (Recall 0.75 규칙) |

</details>

<details>
<summary><b>실험 설계 · 결과 (xgb_base 설정 고정, 같은 5-fold OOF)</b></summary>

<br>

| 실험 | 적용 방식 | 비교 목적 |
|---|---|---|
| A | 원본 비율 | 기준 성능 |
| B1 / B2 | Class Weight `scale_pos_weight` 5 / 14.16 (=유지÷이탈) | 소수 클래스 가중 |
| C1 / C2 | 언더샘플링 이탈:유지 = 1:3 / 1:1 (**학습 fold 안에서만**, 검증 fold는 원래 비율) | 학습 분포 조정 |
| C2 + 보정 | C2 확률을 사전확률 보정 p′ = βp / (βp − p + 1), β = 남긴 유지 회원 비율 0.0706 | 📎 Dal Pozzolo et al., 2015 |

| 실험 | Log Loss ↓ | PR-AUC ↑ | Recall | Precision | F1 | 평균 예측 확률 | 임계값 |
|---|---|---|---|---|---|---|---|
| **A 원본** | **0.1599** | **0.5153** | 0.7501 | 0.3236 | 0.4522 | 0.0632 | 0.081 |
| B1 weight 5 | 0.1964 | 0.5087 | 0.7501 | 0.3242 | 0.4527 | 0.1315 | 0.236 |
| B2 weight 14.16 | 0.2762 | 0.5010 | 0.7501 | 0.3147 | 0.4434 | 0.1973 | 0.380 |
| C1 under 1:3 | 0.2312 | 0.5014 | 0.7501 | **0.3282** | **0.4566** | 0.1569 | 0.318 |
| C2 under 1:1 | 0.4362 | 0.4852 | 0.7501 | 0.3137 | 0.4424 | 0.2758 | 0.608 |
| C2 + 확률 보정 | 0.1776 | 0.4852 | 0.7501 | 0.3137 | 0.4424 | 0.0850 | 0.099 |

실제 이탈률 0.0660 · 출처 `reports/figures/t5_imbalance.csv`

![불균형 대응 실험](../reports/figures/t5_imbalance.png)

</details>

<details>
<summary><b>선정 결과 · 근거 · 한계</b></summary>

<br>

- **선정: A 원본 비율 + 임계값 조정** (Class Weight·샘플링 미적용)
- **근거 (실험)**
  - PR-AUC: 어떤 대응도 원본(0.5153)을 넘지 못함 → 순위 성능 개선 없음. 언더샘플링 1:1은 −0.030으로 가장 큰 손실 (버린 유지 회원 93%만큼 정보 손실)
  - Log Loss: 가중·샘플링 모두 악화 (최대 2.7배) → **확률이 실제보다 부풀려짐** (평균 예측 0.13~0.28 vs 실제 0.066)
  - 확률 보정(C2+보정)은 Log Loss를 일부 회복(0.436 → 0.178)하지만 순위(PR-AUC)는 회복 불가
  - Recall 0.75 지점 Precision 차이는 ±0.01 이내 → 같은 인원을 잡을 때 헛걸음 수가 사실상 같음
  - 📎 위험 예측 모델에서 불균형 보정이 판별력은 개선하지 못하고 보정(calibration)만 망친다는 결과와 일치 (van den Goorbergh et al., 2022)
- **왜 효과가 없나:** 부스팅·포레스트는 순위만 잘 매기면 되고, Recall 목표는 임계값 이동으로 달성 → 가중은 같은 순위를 확률만 키워 다시 표현하는 셈
- **교차 확인:** 튜닝에서도 대부분 모델이 가중 없음(None·1 근처)을 선택
- **한계:** 오버샘플링(SMOTE)은 미실험 (위 제외 사유)

</details>

---

## 2-5. 모델 성능 비교 및 과적합 검증

<details>
<summary><b>체크리스트</b> (18/18 · 해석 5/5)</summary>

- [x] 모든 모델에 동일한 평가 데이터 적용 여부 확인
- [x] 동일한 교차 검증 fold 사용 여부 확인
- [x] 모델별 CV 평균 성능 계산
- [x] 모델별 CV 표준편차 계산
- [x] Log Loss / PR-AUC / Recall / Precision / F1 / ROC-AUC / Accuracy 비교 (7개)
- [x] 모델별 Train 성능 확인
- [x] 모델별 Validation 성능 확인
- [x] Train과 Validation 간 성능 차이 분석
- [x] 과적합 및 과소적합 여부 판단
- [x] 모델별 성능 차이의 원인 분석
- [x] 모델별 장단점 정리
- [x] 오분류 사례 분석
- [x] False Negative(FN) 사례 확인
- [x] False Positive(FP) 사례 확인
- [x] 모델별 Feature Importance 비교
- [x] SHAP 적용 및 주요 변수 영향 분석
- [x] 모델별 결과 및 개선 방향 정리
- [x] 전 모델 비교 노트북 재실행

**중점 해석**
- [x] Recall은 높지만 Precision이 낮은 모델 확인
- [x] PR-AUC는 높지만 Log Loss가 상대적으로 좋지 않은 모델 확인
- [x] 학습 성능은 높지만 검증 성능이 떨어지는 모델 확인
- [x] 특정 사용자 그룹에서 FN이 집중되는지 확인
- [x] 모델별 중요 변수와 예측 패턴의 차이 확인

</details>

<details>
<summary><b>비교 조건 · OOF 성능 비교 (계열별 최고)</b></summary>

<br>

- **조건 일치:** 같은 train 70,000명 · 같은 5-fold (`C.CV`) · 같은 채점 함수 · 같은 임계값 규칙(Recall 0.75) → 차이는 모델 탓만 남음
- **동률 규칙 (팀 공통):** PR-AUC 차이 ≤ fold 표준편차 → 통계적으로 구분 불가로 보고 Log Loss·속도로 결정

| 모델 | Log Loss ↓ | PR-AUC ↑ | fold 표준편차 | 1위와 차이 | Recall | Precision | F1 | ROC-AUC | 동률 |
|---|---|---|---|---|---|---|---|---|---|
| **catboost_tuned** | **0.1550** | **0.5355** | 0.0214 | — | 0.7501 | 0.3438 | 0.4715 | 0.8888 | 기준 |
| xgb_tuned | 0.1573 | 0.5337 | 0.0217 | 0.0019 | 0.7501 | 0.3445 | 0.4721 | **0.8896** | O |
| lgbm_tuned | 0.1612 | 0.5311 | 0.0228 | 0.0044 | 0.7501 | **0.3454** | **0.4730** | 0.8894 | O |
| rf_tuned | 0.1562 | 0.5298 | 0.0236 | 0.0057 | 0.7501 | 0.3400 | 0.4679 | 0.8866 | O |
| logreg_base | 0.1638 | 0.4883 | 0.0234 | 0.0472 | 0.7501 | 0.3265 | 0.4550 | 0.8641 | X |

출처: `results/train_set/2_compare_candidates.md`

![모델별 OOF 지표](../reports/figures/t3_metrics.png)
![fold별 PR-AUC](../reports/figures/t3_fold_pr_auc.png)

- **해석**
  - 트리 4개 계열의 PR-AUC 차이 최대 0.006 < fold 표준편차 0.021~0.024 → **동률** → Log Loss 최저인 CatBoost 선정
  - 로지스틱은 −0.047로 동률 범위 밖 → 비선형·상호작용(예: 자동 갱신 끔 × 결제 이력 짧음)의 가치
  - **Precision 높지만 PR-AUC 낮은 모델:** lgbm_tuned · xgb_tuned는 Recall 0.75 한 지점의 Precision이 CatBoost보다 약간 높지만(0.345 vs 0.344) 곡선 전체(PR-AUC)는 낮음 → 차이 0.001 수준으로 실무상 같음
  - **PR-AUC 비슷하지만 Log Loss 나쁜 모델:** lgbm_tuned — 튜닝이 `scale_pos_weight 1.65`를 골라 확률이 부풀려짐 (Log Loss 0.161, 2-4 실험과 같은 현상)
- **앙상블:** catboost_tuned + xgb_tuned 가중 평균 최고 OOF PR-AUC 0.5369 (+0.0014) → 채택 기준(+0.01) 미달 → 단일 모델 유지

</details>

<details>
<summary><b>과적합 · 과소적합 판단</b></summary>

<br>

| 모델 | train (재예측) | OOF (검증) | test | train − OOF |
|---|---|---|---|---|
| **catboost_tuned** | 0.620 | 0.536 | 0.529 | 0.085 |
| xgb_tuned | 0.620 | 0.534 | 0.530 | 0.087 |
| rf_tuned | 0.614 | 0.530 | 0.528 | 0.084 |
| lgbm_tuned | 0.575 | 0.531 | 0.529 | **0.044** |
| logreg_tuned | 0.493 | 0.488 | 0.485 | 0.005 |
| xgb_base | 0.824 | 0.515 | 0.514 | **0.309** |
| lgbm_base | 0.675 | 0.530 | 0.530 | 0.144 |

PR-AUC 기준 · 출처 `reports/figures/t4_overfit.csv`

![train vs OOF vs test](../reports/figures/t4_overfit.png)
![xgb 학습 곡선](../reports/figures/t4_learning_curve.png)

- **판단**
  - **base 부스팅은 과적합:** xgb_base train 0.824 vs OOF 0.515 · 학습 곡선 valid Log Loss가 83번째 트리에서 최저(0.1611) 후 500번째 0.1664로 상승
  - **튜닝 후 과적합 크게 감소:** 튜닝이 트리 수를 200~800으로 줄이고 학습률을 낮춤 → 차이 0.04~0.09. LightGBM이 가장 작음(잎 15개), 나머지 부스팅 · 포레스트는 0.08 수준으로 비슷
  - **검증 성능 추정은 신뢰 가능:** 모든 모델 OOF와 test 차이 ≤ 0.007 → 처음 보는 데이터 성능이 일관
  - **과소적합 아님:** 트리 모델 모두 단일 변수 규칙(0.424)보다 PR-AUC +0.10 이상. 로지스틱은 train·OOF 차이가 거의 없어 용량 한계(과소적합 쪽)

</details>

<details>
<summary><b>변수 중요도 · SHAP</b></summary>

<br>

![변수 중요도 비교](../reports/figures/t7_importance.png)

| 순위 | catboost_tuned | xgb_tuned (gain) | rf_tuned (impurity) | lgbm_tuned (split) |
|---|---|---|---|---|
| 1 | `last_ok_renew` 0.400 | `last_ok_renew` 0.749 | `last_ok_renew` 0.455 | `tx_cnt` 0.091 |
| 2 | `tx_cnt` 0.088 | `last_plan_days` 0.056 | `last_plan_days` 0.079 | `tenure_days` 0.089 |
| 3 | `tenure_days` 0.070 | `days_since_last_log` 0.022 | `days_since_last_log` 0.057 | `daily_plan_price` 0.077 |

정규화한 비율 · 출처 `reports/figures/t7_importance.csv`

- **모델 간 차이:** 부스팅·포레스트는 `last_ok_renew`에 40~75% 집중 / LightGBM split 중요도는 "몇 번 나눴나"라 값 종류가 많은 연속 변수가 위로 감 → 계산 방식 차이이지 모델이 다른 걸 본 것이 아님
- **SHAP (catboost_tuned, test, 📎 Lundberg & Lee, 2017; Lundberg et al., 2020 TreeSHAP)**

| 변수 | 평균 \|SHAP\| | 방향 |
|---|---|---|
| `last_ok_renew` | 0.761 | 값↑ 이탈↓ (자동 갱신 유지 → 유지) |
| `secs_30d_sum` | 0.194 | 값↑ 이탈↓ (최근 30일 많이 들을수록 유지) |
| `tx_cnt` | 0.188 | 값↑ 이탈↓ (결제 이력 많을수록 유지) |
| `daily_plan_price` | 0.171 | 값↑ 이탈↑ (일당 요금 높을수록 이탈) |
| `registered_via` | 0.148 | 범주 (가입 경로 3·4번 이탈↑, 7번 이탈↓) |

![SHAP summary](../results/train_set/4_figures/shap_summary_catboost_tuned.png)

- **세 방법(내장 · Permutation · SHAP) 1위 일치** — test에서 `last_ok_renew` 값만 무작위로 섞어도 PR-AUC가 0.529 → 0.121로 0.408 하락
- SHAP은 "모델이 이 변수를 이렇게 썼다"는 뜻 → **인과(이 변수 때문에 이탈)로 해석하지 않음**

</details>

<details>
<summary><b>오분류 분석 — FN · FP (test, catboost_tuned)</b></summary>

<br>

| 변수 평균 | TP (잡은 이탈) | **FN (놓친 이탈)** | **FP (헛걸음)** | TN (유지) |
|---|---|---|---|---|
| 회원 수 | 1,513 | 466 | 2,933 | 25,088 |
| `last_ok_renew` | 0.022 | **0.983** | 0.071 | 0.997 |
| `tx_cnt` | 8.8 | **15.7** | 9.7 | 16.5 |
| `days_since_last_log` | 28.9 | 38.7 | **9.0** | 24.7 |
| `last_plan_days` | 87.1 | 30.0 | 57.4 | 30.0 |
| `daily_plan_price` | 4.55 | 4.67 | **4.95** | 4.31 |

출처 `reports/figures/t8_fn_profile.csv`

- **FN (놓친 이탈자) 특징:** **98%가 자동 갱신을 켜 둔 회원** · 결제 이력·플랜이 유지 회원(TN)과 같음 → 결제 실패·외부 요인 등 **현재 데이터에 없는 이유**로 떠난 것으로 추정 (미확인)
  - 자동 갱신 회원 구간만 보면 PR-AUC 0.059 (이탈률 1.9%의 3배) vs 자동 갱신 끈 회원 구간 0.640 → 남은 오류는 이 구간에 몰림
- **FP (헛걸음) 특징:** 자동 갱신을 끈 회원(93%) · 최근까지 청취(마지막 청취 9일 전) · 일당 요금 높음 → 수동 결제로 계속 이용하는 회원을 이탈로 오인
- **그룹별 FN 집중**

![그룹별 FN 비율](../reports/figures/t8_fn_by_group.png)

- 이탈자 중 놓친 비율: 가입 경로 `registered_via` 7번 **46%** (자동 갱신 비중 높음) vs 3·4번 11~16% / 전체 23% → 가입 경로보다 **자동 갱신 여부**가 FN을 가름

</details>

<details>
<summary><b>모델별 장단점 · 개선 방향</b></summary>

<br>

| 모델 | 장점 | 단점 | 개선 방향 |
|---|---|---|---|
| catboost_tuned | PR-AUC·Log Loss 1위, 범주 변수 직접 처리 | 학습 느림(41초), SHAP 계산에 별도 처리 필요 | — (최종) |
| xgb_tuned | ROC-AUC 1위, 가장 빠름(2.3초) | base 설정은 과적합 심함 | 대안 모델로 보관 |
| rf_tuned | 안정적, Log Loss 2위 | 느림(58초) | — |
| lgbm_tuned | 순위 성능 동률, train−OOF 차이 가장 작음, Recall 0.75 지점 Precision 1위 | 튜닝이 가중을 골라 Log Loss 0.161 | 탐색 범위에서 `scale_pos_weight` 제외 |
| logreg | 해석 쉬움, 과적합 없음 | PR-AUC −0.047 (상호작용 표현 불가) | 상호작용 변수 추가 |

</details>

---

## 2-6. 최종 모델 선정 및 테스트

<details>
<summary><b>체크리스트</b> (13/13)</summary>

- [x] 최종 모델 선정 기준 확정
- [x] 후보 모델별 검증 성능 비교
- [x] 핵심 평가 지표를 기준으로 후보 모델 선정
- [x] 비즈니스 목표와 모델 성능의 적합성 검토
- [x] 최종 모델 선정 이유 작성
- [x] 최종 모델의 하이퍼파라미터 확정
- [x] 최종 예측 임계값(Threshold) 결정
- [x] OOF 예측값을 활용한 임계값 선정 근거 기록
- [x] 최종 학습 데이터로 모델 재학습
- [x] 테스트 데이터에 대한 최종 예측 수행
- [x] 최종 Log Loss / PR-AUC / Recall·Precision / F1 / ROC-AUC·Accuracy 측정
- [x] 테스트 결과와 검증 결과 차이 분석
- [x] 최종 모델의 한계 및 개선 가능성 기록

</details>

<details>
<summary><b>선정 기준 · 선정 이유</b></summary>

<br>

- **선정 기준 (순서대로 적용, `analysis/compare.py`)**
  1. OOF PR-AUC 최고
  2. 1위와 차이 ≤ fold 표준편차면 동률 → Log Loss 낮은 쪽
  3. 그래도 비슷하면 학습 속도·단순성
  4. 앙상블은 단일 최고보다 +0.01 이상일 때만 채택
- **최종: `catboost_tuned`**
  - PR-AUC 1위 (0.5355) · 트리 4개 계열과 동률 범위 → Log Loss(0.1550) 1위
  - 성능 차이의 통계적 확인: test 부트스트랩 1,000회에서 다른 트리 모델과의 PR-AUC 차이 95% 구간이 0을 포함 → 순위 성능은 같고, 확률 품질(Log Loss)로 선택 ([6_final_model_evaluation.ipynb](../reports/6_final_model_evaluation.ipynb) 7절)
  - 비즈니스 적합성: Recall 0.75에서 Precision 0.34 → 연락 3명 중 1명이 실제 이탈자 (무작위 연락 0.066의 **5배**)

</details>

<details>
<summary><b>임계값 결정</b></summary>

<br>

- **규칙:** OOF에서 Recall ≥ 0.75를 만족하는 가장 높은 임계값 → **0.103** (약 0.10)
- **OOF로 정하는 이유:** test로 정하면 test 정보가 운영 규칙에 새어 들어가 test 성능이 낙관적으로 나옴 → train OOF로만 결정
- **0.75 근거:** [metric_rationale.md](../reports/metric_rationale.md) 2절
  - 0.10 아래 구간(0.045~0.10) 회원의 실제 이탈률 5.2% < 전체 평균 6.6% (test 기준) → 더 내려 연락해도 무작위보다 못함
  - Recall 0.80으로 올리면 연락 인원 +30% (14.4% → 18.7%), 추가 연락자 중 이탈자 7.7%
- 참고: F1 최대 임계값은 0.252 (OOF Recall 약 0.60) → Recall 우선 목표에 맞춰 더 낮은 0.10 채택

</details>

<details>
<summary><b>최종 테스트 결과 (test 30,000명, 1회)</b></summary>

<br>

| 구분 | Log Loss ↓ | PR-AUC ↑ | Recall | Precision | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|---|---|
| OOF (검증) | 0.1550 | 0.5355 | 0.7501 | 0.3438 | 0.4715 | 0.8888 | 0.8891 |
| **TEST** | **0.1548** | **0.5290** | **0.7645** | **0.3403** | **0.4710** | **0.8920** | **0.8867** |
| 차이 | −0.0003 | −0.0066 | +0.0144 | −0.0035 | −0.0005 | +0.0032 | −0.0024 |

- 혼동행렬: TP 1,513 · FN 466 · FP 2,933 · TN 25,088

<p>
<img src="../reports/figures/t6_confusion.png" width="32%">
<img src="../reports/figures/t6_roc.png" width="32%">
<img src="../reports/figures/t6_pr.png" width="32%">
</p>

- **검증-테스트 차이 분석:** PR-AUC 차이 0.007 < fold 표준편차 0.021 → **검증 성능이 그대로 재현**, test 과적합·분할 편향 없음
  - Recall +0.014: 임계값을 OOF에서 정해 test에 그대로 적용 → 이탈자 분포의 표본 차이로 생기는 정상 범위
- **확률 신뢰도:** test 평균 예측 6.69% vs 실제 이탈률 6.60% → 확률을 비용 계산에 그대로 써도 됨
- **Kaggle 제출:** 같은 모델 · 4월 만료 회원 907,471명 → Log Loss **Private 0.1102 · Public 0.1116** (누수 수정 전 모델 Private 0.124보다 개선)

</details>

---

## 2-7. 최종 모델 활용 및 비즈니스 적용 방안

<details>
<summary><b>체크리스트</b> (14/14)</summary>

- [x] 회원별 이탈 확률 예측 방식 설명
- [x] 위험 등급 분류 기준 설정
- [x] 위험 등급별 회원 수 확인
- [x] 주요 이탈 위험 신호 확인
- [x] Feature Importance를 통한 주요 변수 확인
- [x] SHAP을 통한 변수별 예측 영향 분석
- [x] 위험 고객 그룹 구분
- [x] 고객별 리텐션 전략 수립
- [x] 캠페인 우선순위 설정
- [x] 모델 예측 결과의 활용 가능성 검토
- [x] 실제 적용 시 한계 및 주의사항 작성
- [x] 실제 분석 결과와 연결되는 대응 전략인지 확인
- [x] 모델의 예측 확률과 실제 이탈 원인을 구분
- [x] 확인되지 않은 원인을 확정적으로 표현하지 않기

</details>

<details>
<summary><b>예측 방식 · 위험 등급</b></summary>

<br>

- **예측 방식:** 회원의 기준일까지 결제·청취 기록 22개 변수 → 최종 모델 → 이탈 확률 0~1 → 등급 → Streamlit 앱(`app/`)에서 목록·원인 TOP3 제공
- **등급 기준 (앱 `app/core.py`와 동일)**
  - 고위험: OOF Recall 0.50 지점 임계값(**0.320**) 이상 → 확실한 이탈 예상, 쿠폰 등 비용 드는 조치
  - 중위험: 최종 임계값(**0.103**) 이상 → Recall 0.75를 채우는 구간, 안내 메시지 등 저비용 조치
  - 저위험: 0.103 미만

| 등급 | 확률 구간 | 회원 수 (test) | 회원 비율 | 실제 이탈률 | 전체 이탈자 중 비중 |
|---|---|---|---|---|---|
| 고위험 | ≥ 0.320 | 1,909 | 6.4% | **52.5%** | 50.6% |
| 중위험 | 0.103 ~ 0.320 | 2,537 | 8.5% | 20.1% | 25.8% |
| 저위험 | < 0.103 | 25,554 | 85.2% | 1.8% | 23.5% |

![위험 등급](../reports/figures/t9_risk_tiers.png)

- **캠페인 우선순위:** 고위험(6%의 회원으로 이탈자 51%) → 중위험 → 저위험은 일반 마케팅
- **누적 이득:** 확률 상위 1% 연락 → 정밀도 0.87 · 상위 5% → 이탈자 43% · 상위 10% → **65.1% 포착 (Top-decile lift 6.5)** — 이탈 예측의 업계 표준 비교 지표 (📎 Neslin et al., 2006)

![누적 이득 곡선](../reports/figures/t9_gain.png)

</details>

<details>
<summary><b>위험 신호 · 대응 전략 (분석 결과와 연결)</b></summary>

<br>

| 위험 상황 | 근거 변수 (SHAP 방향) | 예측 결과 해석 | 추천 대응 |
|---|---|---|---|
| 자동 갱신 끔·해지 | `last_ok_renew` = 0 (최대 영향) · `cancel_ratio`↑ | 다음 결제를 스스로 해야 하는 상태 | 결제일 전 갱신 안내 · 자동 갱신 재설정 혜택 |
| 결제 이력 짧음 | `tx_cnt`↓ (이탈↑) | 서비스 정착 전 | 신규 회원 온보딩 혜택 |
| 최근 청취량 적음 | `secs_30d_sum`↓ (이탈↑) | 이용 활성도 낮음 | 신곡·플레이리스트 추천 |
| 고가 요금제 | `daily_plan_price`↑ (이탈↑) | 가격 부담 가능성 | 할인·저가 플랜 제안 |
| 특정 가입 경로 | `registered_via` 3·4번 | 경로별 이탈률 13~17% (평균 2배) | 경로별 맞춤 혜택 검토 |

- **표현 원칙**
  - 표의 "근거 변수"는 **모델이 이탈 확률을 높게 준 신호**이지 확인된 이탈 원인이 아님 → "가격 부담 가능성"처럼 추정형으로 표기
  - 회원별 원인은 SHAP 기준 상위 3개 변수로 앱에 표시 (같은 원칙 적용)
- **적용 시 한계·주의**
  - FN 466명(놓친 이탈자 24%)은 거의 전부 자동 갱신 회원 → 행동 기반 캠페인으로 못 잡음 → 결제일 전 일괄 안내 같은 규칙 기반 대응이 맞음
  - 캠페인 효과(쿠폰 받으면 정말 남는가)는 모델이 알 수 없음 → 실제 적용 시 무작위 대조군(A/B) 필요
  - 2017년 데이터 · 표본 10만 명 → 현재 서비스에 쓰려면 최신 데이터로 재학습

</details>

---

## 2-8. 최종 결과 및 결론

<details>
<summary><b>체크리스트</b> (11/11 · 첨부 10/10)</summary>

- [x] 최종 선정 모델명 작성
- [x] 최종 모델의 하이퍼파라미터 정리
- [x] 최종 평가 지표 및 점수 정리
- [x] 베이스라인 대비 성능 개선 여부 작성
- [x] 모델별 성능 비교 결과 요약
- [x] 최종 모델 선정 근거 작성
- [x] 프로젝트 목표 달성 여부 평가
- [x] 모델의 한계 및 데이터의 한계 정리
- [x] 추가 개선 방향 작성
- [x] 비즈니스 활용 기대효과 작성
- [x] 최종 결론 작성

**최종 첨부 자료**
- [x] 모델별 성능 비교표 (`t3_compare.csv`, `results/train_set/2_compare_all.csv`)
- [x] 평가 지표 시각화 (`t3_metrics.png`)
- [x] Confusion Matrix (`t6_confusion.png`)
- [x] ROC Curve (`t6_roc.png`)
- [x] Precision-Recall Curve (`t6_pr.png`)
- [x] Feature Importance (`t7_importance.png`)
- [x] SHAP 분석 결과 (`results/train_set/4_figures/`)
- [x] Optuna 최적 파라미터 (2-3, `results/train_set/1_scores/*_tuned.json`)
- [x] 최종 모델 선정 근거 (2-6)
- [x] 최종 테스트 결과 (`results/train_set/3_final/final_report.json`)

</details>

<details>
<summary><b>최종 결과</b></summary>

<br>

- **최종 모델:** `catboost_tuned`
- **하이퍼파라미터:** `iterations 800` · `learning_rate 0.0217` · `depth 6` · `l2_leaf_reg 1.16` · 범주 `city`·`registered_via` · 임계값 0.103
- **TEST:** Log Loss 0.1548 · PR-AUC 0.5290 · Recall 0.7645 · Precision 0.3403 · F1 0.4710 · ROC-AUC 0.8920 · Accuracy 0.8867 (부트스트랩 95% 구간: PR-AUC 0.507~0.550 · Recall 0.75~0.78)
- **베이스라인 대비:** Log Loss −36% (사전확률 0.243 → 0.155) · PR-AUC +0.11 (단일 규칙 0.424 → 0.536) · 무작위 대비 PR-AUC 8배
- **목표 달성 여부**
  - Recall ≥ 0.75 목표: **달성** (test 0.765)
  - 연락 효율: Precision 0.34 = 무작위 연락 대비 5배 · 상위 10% 연락으로 이탈자 65% 포착
  - 검증-테스트 일관성: PR-AUC 차이 0.007 → 일반화 확인
  - Kaggle 제출 Log Loss Private 0.1102 · Public 0.1116

</details>

<details>
<summary><b>한계 · 개선 방향 · 기대효과 · 결론</b></summary>

<br>

- **누수 수정 이력:** 처음 기준일 02-28은 2월 갱신 결제(= 정답)를 변수에 포함 → 공식 기준일 01-31로 수정 ([전처리 결과서](preprocessing_report.md) 1-6). 수정 전 내부 PR-AUC 0.83은 부풀려진 값이었고, 수정 후 0.53이 실제 운영 수준 (Kaggle 점수는 오히려 0.124 → 0.110으로 개선)
- **성능 상한의 원인:** 이탈자의 25%는 자동 갱신을 켠 채 떠남 → 이 구간 PR-AUC 0.059 · 놓친 이탈자의 98% → 결제·청취 기록에 신호가 없음
  - 확인 실험: 튜닝(+0.001~0.018) · 앙상블(+0.001) · 불균형 대응(개선 없음) · 추가 변수 3종(결제 수단, 과거 이탈 이력, 로그 유무: +0.013, Precision 변화 없음) → 모델 쪽 개선은 0.53~0.54에서 수렴
- **변수 의존도:** `last_ok_renew` 제외 시 xgb_base OOF PR-AUC 0.515 → 0.403 (−0.113), Recall 0.75 지점 Precision 0.324 → 0.196 (`t10_drop_leak.csv`) → 자동 갱신 상태가 핵심 신호
- **데이터 한계:** 10만 명 표본 · 2017년 · 공개 데이터에 결제 실패·고객 문의 기록 없음
- **개선 방향**
  1. 결제 실패 · 카드 만료 · 고객센터 문의 데이터 확보 → 자동 갱신 이탈자 탐지 (가장 효과 큼)
  2. 학습 데이터를 전체 99만 명으로 확대
  3. 자동 갱신 회원은 모델 대신 결제일 전 일괄 안내 등 규칙 기반 운영
  4. 쿠폰 · 메시지 효과는 A/B 테스트로 측정 후 등급 기준(0.32) 재조정
- **기대효과:** 전체 회원의 15%(고·중위험)에만 연락해 이탈자의 76% 포착 → 전원 연락 대비 비용 약 1/7로 같은 대상 대부분 커버 (쿠폰 효과 자체는 별도 검증 필요)
- **결론**
  - 5개 계열 10개 실험을 같은 조건으로 비교 → 트리 4개 계열이 동률, Log Loss 기준으로 CatBoost 선정
  - 불균형 대응은 실험 결과 가중·샘플링 없이 임계값 조정이 최선
  - 남은 오류는 모델이 아니라 데이터에 없는 정보(자동 갱신 이탈) 때문 → 다음 단계는 새 데이터 확보

</details>

---

## 2-9. 트러블슈팅

**개발 · 실험 중 발생한 문제와 원인 · 조치 · 결과. 결론에 영향을 준 문제는 모두 수정 후 재실험함.**

<details>
<summary><b>데이터 · 평가</b></summary>

<br>

| 문제 | 원인 | 조치 | 결과 |
|---|---|---|---|
| 내부 성능과 Kaggle 성능 불일치 (내부 PR-AUC 0.83 · Kaggle 0.124) | 변수 기준일 2/28 → 2월 만료 회원의 2월 갱신 결제(= 정답)가 변수에 포함 | 기준일을 공식 라벨 코드 historyCutoff(1/31)로 수정, 전 모델 재학습 | 내부 PR-AUC 0.53 · Kaggle Private 0.110 (개선) · [전처리 결과서 1-6](preprocessing_report.md) |
| 기본 임계값 0.5로 이탈자 대부분 놓침 | 이탈률 6.6% → 예측 확률 대부분 0.5 미만 | OOF Recall 0.75 지점 임계값 사용 | test Recall 0.765 |
| 불균형 보정 시 Log Loss 악화 | 가중치 · 언더샘플링이 확률을 부풀림 | 원본 비율 유지 + 임계값 조정 (2-4) | PR-AUC 유지 · 확률 신뢰도 유지 (ECE 0.003) |
| LightGBM 튜닝 모델 Log Loss 악화 (0.156 → 0.161) | 튜닝이 `scale_pos_weight 1.65` 선택 | 선정 기준 PR-AUC, Log Loss는 동률 판단용 | 선정 결과에 영향 없음 |

</details>

<details>
<summary><b>코드 · 협업</b></summary>

<br>

| 문제 | 원인 | 조치 | 결과 |
|---|---|---|---|
| 병합 후 임계값 기준 Recall 0.80 · CatBoost 범주 처리 제거 | 데이터 전환 커밋이 이전 버전 공통 파일(`common/config.py`, `models/cat.py`)로 덮어씀 | Recall 0.75 · 범주 처리 파이프라인 복구, 팀원 설정(BASE) 유지 | CatBoost · LightGBM base · tuned 재학습 → 최종 모델 동일 (catboost_tuned) |
| 리허설 결과가 실험 폴더에 잔존 (`catboost_base_dry`) | 위 덮어쓴 설정 상태에서 `--dry` 실행 (2만 명 · 3회, 임계값 0.038 = Recall 0.80 기준) | 비교표는 `_dry` 자동 제외, 파일은 `archive/rehearsal_dry/`로 이동 | 공식 결과와 분리 |
| CatBoost 범주 변수 학습 오류 | `city` · `registered_via`가 실수(1.0)로 저장 → CatBoost 범주는 정수 · 문자만 허용 | 파이프라인 첫 단계에서 정수 변환(`cats_to_int`) | 범주 처리 정상 |
| CatBoost SHAP 계산 실패 | 파이프라인 모델은 SHAP TreeExplainer 직접 적용 불가 | CatBoost 내장 SHAP(`ShapValues`) 사용 | 앱 회원별 원인 TOP3 정상 |
| 앱에 수정 전 데이터가 선택지로 노출 | 앱이 `results/*/3_final` 폴더를 모두 탐색 | 수정 전 결과를 `archive/sample_set_before_leak_fix/`로 이동 | 선택지 `train_set.csv`만 표시 |
| 실험 노트북이 개인 PC 경로 참조 (로지스틱) | 로컬 CSV 절대 경로 하드코딩 | 공통 하이퍼파라미터 테스트 예시로 교체 | 모든 환경에서 실행 가능 |
| MLP 비교 노트북 결론이 수정 전 수치 | 데이터 전환 후 결론 미갱신 | 재실행 후 결론 갱신 | MLP 0.514 < CatBoost 0.536 |
| Kaggle 제출 변수 생성 시 메모리 부족 위험 | 청취 로그 약 30GB | 청크 단위 누적 집계 (`analysis/kaggle_submit.py`) | 90.7만 명 변수 생성 |

</details>

---

## 최종 작성 및 검수

<details>
<summary><b>체크리스트</b> (9/9)</summary>

- [x] 각 모델 담당자의 실험 결과 취합
- [x] 실험 환경 및 라이브러리 버전 확인 (아래)
- [x] 리허설 결과와 실제 최종 실험 결과 구분 (`*_dry`는 노트북·비교에서 자동 제외)
- [x] 모든 모델의 평가 조건 일치 여부 확인 (같은 분할·fold·채점 함수·임계값 규칙)
- [x] 평가 지표의 계산 기준 및 임계값 기록 (2-1, 2-6)
- [x] 보고서 수치와 실제 실행 결과 대조 (모든 표 = 노트북 출력·json 값)
- [x] 표·그래프에 실험명 및 데이터 구분 표시 (그림 제목에 모델명·OOF/test 명시)
- [x] 최종 모델 파일과 보고서의 모델명 일치 확인 (`3_final/final_model.json` = `catboost_tuned`)
- [x] 최종 보고서 작성 및 검수

</details>

<details>
<summary><b>실험 환경</b></summary>

<br>

| 항목 | 버전 |
|---|---|
| Python | 3.12.16 (macOS arm64) |
| numpy / pandas | 2.2.6 / 2.3.3 |
| scikit-learn | 1.6.1 |
| xgboost / lightgbm / catboost | 2.1.4 / 4.7.0 / 1.2.10 |
| optuna / shap | 5.1.0 / 0.54.1 |
| 변수 파일 버전 | `train_set@792d4983` (md5 앞 8자리, 점수 json에 기록) |

출처: `reports/figures/t0_env.csv`

</details>

<details>
<summary><b>📎 참고 문헌</b></summary>

<br>

- Akiba, T. et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD*.
- Bergstra, J. et al. (2011). Algorithms for Hyper-Parameter Optimization. *NeurIPS*. (TPE)
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1).
- Cawley, G. C. & Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. *JMLR*, 11.
- Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
- Dal Pozzolo, A. et al. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. *IEEE SSCI*.
- Davis, J. & Goadrich, M. (2006). The Relationship Between Precision-Recall and ROC Curves. *ICML*.
- Elkan, C. (2001). The Foundations of Cost-Sensitive Learning. *IJCAI*.
- Grinsztajn, L. et al. (2022). Why do tree-based models still outperform deep learning on tabular data? *NeurIPS Datasets and Benchmarks*.
- Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*.
- Kohavi, R. (1995). A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection. *IJCAI*.
- Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*. (SHAP)
- Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2. (TreeSHAP)
- Neslin, S. A. et al. (2006). Defection Detection: Measuring and Understanding the Predictive Accuracy of Customer Churn Models. *Journal of Marketing Research*, 43(2).
- Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
- Saito, T. & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLoS ONE*, 10(3).
- Shwartz-Ziv, R. & Armon, A. (2022). Tabular data: Deep learning is not all you need. *Information Fusion*, 81.
- van den Goorbergh, R. et al. (2022). The harm of class imbalance corrections for risk prediction models. *JAMIA*, 29(9).
- Varma, S. & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7.
- Verbeke, W. et al. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research*, 218(1).

</details>
