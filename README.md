<div align="left">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo_dark.png">
  <img src="docs/images/logo_light.png" alt="StayTune - 구독형 음악 서비스 고객 이탈 예측 분석 시스템" width="300">
</picture>

**구독 만료를 앞둔 회원 중 다음 달 떠날 회원을 미리 찾고,<br>이유와 대응까지 한 화면에서 제시하는 리텐션 의사결정 시스템**

<!-- 배포 후 Live Demo 링크 교체 -->
[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?logo=streamlit&logoColor=white)](#5-시스템-화면)
![Python](https://img.shields.io/badge/Python-3.10~3.12-3776AB?logo=python&logoColor=white)
[![Kaggle](https://img.shields.io/badge/Kaggle-KKBox_Churn-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge)

| 분석 회원 | 변수 | 이탈률 | 최종 모델 | 성능 (test) | 상위 10% 연락 시 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 100,000명 | 22개 | 6.6% | CatBoost | Recall 0.76 · Precision 0.34 · PR-AUC 0.53 | 이탈자 65% 포착 (무작위 대비 6.5배) |


## 1. 프로젝트 개요

### 배경

구독 서비스는 신규 고객 확보보다 기존 고객 유지 비용이 낮음. 떠날 회원을 미리 알면 쿠폰 · 안내로 붙잡을 수 있음.

- **데이터 선정**: KKBox(대만 최대 음원 스트리밍)가 Kaggle에 공개한 실제 구독 데이터. 결제 · 청취 · 회원 정보가 모두 있어 행동 기반 분석 가능
- **정답 기준**: 이탈 정의가 공식 라벨 코드(`WSDMChurnLabeller.scala`)로 공개되어 재현 가능
- **규모**: 회원 99만 명 · 결제 2,100만 건 · 청취 기록 4억 행(30GB) → 대용량 처리와 표본 설계 필요

### 이탈 정의

**이탈 = 구독 만료 후 30일 안에 유효한 갱신 결제가 없음.** 단순 미접속이나 해지 요청과 다름.

- `is_churn = 1`: 2017년 2월 만료 후 30일 안에 재구독하지 않음 — 6,597명 (6.6%)
- `is_churn = 0`: 30일 안에 재구독 — 93,403명 (93.4%)

### 목표 · KPI

**이탈자를 최대한 잡되, 모델이 무작위보다 나은 범위까지만 연락함** [4]. 근거: [4-4. 임계값 선정](#4-4-임계값-선정--위험-등급)

| 구분 | 지표 | 목표 | 근거 |
|---|---|---|---|
| 모델 | Recall | 0.75 이상 | 놓친 이탈자(매출 손실) 최소화 |
| 모델 | Precision | Recall 0.75에서 최대 | 쿠폰 · 연락 낭비 최소화 |
| 모델 선정 | PR-AUC | 최고 | 이탈 6.6% 불균형 데이터에 적합 [2] |
| 외부 비교 | Log Loss | 최저 | Kaggle 공식 지표 |
| 비즈니스 | Top-decile lift | 최대 | 상위 10%에 연락할 때 무작위 대비 이탈자 포착 배수 [3] |
| 비즈니스 | 예상 순이익 | 양수 | 회복 매출 − 캠페인 비용 [4] |

### 주요 기능

- **이탈 위험 예측**: 회원별 이탈 확률 → 고 · 중 · 저위험 등급
- **원인 설명**: SHAP으로 회원마다 확률을 올린 요인 상위 3개 표시
- **What-if 진단**: 청취량 · 요금제를 바꿨을 때 위험도 재예측
- **리텐션 메시지**: 원인별 대응 메시지 초안 생성 (Claude API, 미연결 시 규칙 템플릿)
- **캠페인 예산**: 비용 · 회복률 가정으로 대상 인원과 예상 순이익 계산

---

## 2. 시스템 구성

<!-- 구성도 이미지(docs/images/architecture.png)를 넣으면 아래 img 주석을 풀고 mermaid 블록 삭제 -->
<!-- <img src="docs/images/architecture.png" width="100%"> -->

```mermaid
flowchart LR
    A[Kaggle 원본<br>4개 테이블 · 30GB] --> B[변수 생성<br>data/]
    B --> C[표본 10만 명<br>변수 22개]
    C --> D[모델 5종 학습 · 튜닝<br>models/ · common/]
    D --> E[비교 · 최종 선정<br>analysis/]
    E --> F[Streamlit 앱<br>app/]
    E --> G[Kaggle 제출]
```

### 기술 스택

| 분류 | 기술 |
|---|---|
| 언어 · 데이터 | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![PyArrow](https://img.shields.io/badge/PyArrow-555555?style=flat-square) |
| 모델 | ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-006600?style=flat-square) ![LightGBM](https://img.shields.io/badge/LightGBM-9ACD32?style=flat-square) ![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=flat-square) |
| 튜닝 · 해석 | ![Optuna](https://img.shields.io/badge/Optuna-2C3E50?style=flat-square) ![SHAP](https://img.shields.io/badge/SHAP-FF0D57?style=flat-square) |
| 시각화 · 앱 | ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square) ![Altair](https://img.shields.io/badge/Altair-1F77B4?style=flat-square) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) |
| 협업 | ![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white) ![Google Drive](https://img.shields.io/badge/Google_Drive-4285F4?style=flat-square&logo=googledrive&logoColor=white) |

---

## 3. 데이터

### 3-1. 출처 · 표본

**원본 4개 테이블을 회원 1명 = 1줄로 요약하고, 10만 명을 층화 추출함.**

- **출처**: Kaggle [WSDM - KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge) — 정답(`train`) · 결제(`transactions`) · 청취(`user_logs`) · 회원(`members_v3`)
- **기준일**: 2017-01-31까지의 결제 · 청취 기록만 사용 (가입 기간은 2017-02-01 기준). 공식 라벨 코드와 같은 기준으로, 정답을 만드는 2월 결제가 변수에 섞이지 않게 함
- **표본**: 회원 정보가 있는 회원 중 10만 명 층화 추출 (이탈률 6.6% 유지)
- **분할**: train 7만 / test 3만 (7:3 층화)
- **보관**: 데이터 파일은 Kaggle 약관 · 용량 때문에 공유 드라이브로 관리 (git 제외)

### 3-2. EDA 핵심 발견

**갱신 상태 · 결제 이력이 가장 강한 이탈 신호이고, 청취 변수는 단독으로는 약함.**

| 발견 | 수치 | 이후 처리 |
|---|---|---|
| 클래스 불균형 | 이탈 6.6% : 유지 93.4% | PR-AUC로 평가 · 층화 분할 |
| 품질 불량 컬럼 | `gender` 결측 65% · `bd`(나이) 이상값 67% | 변수에서 제외 |
| 청취 공백이 길수록 이탈 소폭 증가 | 마지막 청취 후 0일 6.0% → 31일 이상 8.0% | `days_since_last_log` |
| 요금제 기간별 이탈 차이 | 월정액(8 ~ 30일) 5.2% vs 7일 이하 54.2% · 31일 이상 47.2% | `last_plan_days` |
| 가입 경로별 이탈 차이 | 경로 7: 3.1% vs 경로 4: 17.4% | `registered_via` |
| 자동 갱신 상태 | 자동 갱신 유지 2.0% vs 아님 34.6% (단독 AUC 0.82) | `last_ok_renew` |
| 결제 이력 | 이탈자 결제 수 중앙값 9건 vs 유지자 17건 | `tx_cnt` |

그림 · 표: [reports/1_eda.ipynb](reports/1_eda.ipynb)

### 3-3. 전처리

**최종 데이터 결측 0개.** 행동 기록이 없으면 0으로 채움 (결측 자체가 "행동 안 함"이라는 정보 [6]).

- **`gender` · `bd`**: 변수 제외 — 결측 65% · 이상값 67%
- **회원 정보 없는 회원 (11.7%)**: 표본 제외 — 가입 기간 계산 불가
- **결제 · 청취 기록 없음**: 0으로 채움
- **하루 청취 24시간 초과 · 음수**: 0 ~ 86,400초로 자름 — 기록 오류
- **숫자 아닌 열 · 상수 열 · 중복 열**: 학습 직전 자동 제외 (`common/data.py`)

### 3-4. 변수 22개

**파생 20개 + 원본 그대로 2개.** 결제 · 청취 기록을 회원 단위로 요약해 만듦.

| 그룹 | 개수 | 핵심 내용 | 대표 변수 |
|---|:---:|---|---|
| 결제 | 6 | 갱신 상태 · 결제 이력 · 가격 | `last_ok_renew` · `tx_cnt` · `cancel_ratio` |
| 청취량 | 9 | 최근 얼마나 들었나 · 늘었나 줄었나 | `secs_7d_sum` · `secs_trend_14d` |
| 청취 습관 | 4 | 공백 · 다양성 · 끝까지 듣는지 | `days_since_last_log` · `unique_mean` |
| 회원 | 3 | 가입 기간 · 지역 · 가입 경로 | `tenure_days` · `city` · `registered_via` |

원본 컬럼 전체 · 계산식 · 단독 AUC: **[docs/FEATURES.md](docs/FEATURES.md)**

<details>
<summary><b>변수 22개 한눈에 보기 (원본 / 파생)</b></summary>

<br>

| 그룹 | 변수 | 구분 | 정의 |
|---|---|---|---|
| 결제 | `last_ok_renew` | 파생 | 마지막 결제가 자동 갱신이면서 해지가 아님 (0/1) |
| 결제 | `tx_cnt` | 파생 | 결제 건수 |
| 결제 | `cancel_ratio` | 파생 | 해지 결제 비율 |
| 결제 | `daily_plan_price` | 파생 | 마지막 요금제의 하루 가격 (정가 ÷ 기간) |
| 결제 | `last_plan_days` | 파생 | 마지막 요금제 기간 |
| 결제 | `is_discounted` | 파생 | 할인 결제 경험 (0/1) |
| 청취량 | `secs_7d_sum` · `secs_14d_sum` · `secs_30d_sum` | 파생 | 최근 7 · 14 · 30일 청취 시간 합 |
| 청취량 | `secs_7d_mean` · `secs_14d_mean` · `secs_30d_mean` | 파생 | 같은 기간, 청취한 날 하루 평균 |
| 청취량 | `secs_trend_14d` | 파생 | 최근 14일 합 − 직전 14일 합 (음수 = 감소) |
| 청취량 | `total_day` | 파생 | 청취한 날 수 |
| 청취량 | `monthly_total_sec_mean` | 파생 | 청취한 날 하루 평균 청취 시간 |
| 습관 | `days_since_last_log` | 파생 | 마지막 청취 후 지난 일수 |
| 습관 | `unique_mean` | 파생 | 하루 평균 고유 곡 수 |
| 습관 | `ration_almost` | 파생 | 곡을 거의 끝까지 들은 비율 |
| 습관 | `ratio_25` | 파생 | 곡을 25% 미만만 들은 비율 |
| 회원 | `tenure_days` | 파생 | 가입 후 지난 일수 |
| 회원 | `city` | 원본 | 거주 도시 코드 |
| 회원 | `registered_via` | 원본 | 가입 경로 코드 |

</details>

---

## 4. 모델링 · 평가

### 4-1. 모델 · 검증 방법

**5개 모델을 같은 분할 · 같은 교차검증 · 같은 튜닝 횟수로 비교함** (`common/`).

- **로지스틱 회귀**: 기준 모델 — 단순하고 해석 쉬움
- **랜덤 포레스트**: 배깅 계열 대표
- **XGBoost**: 부스팅 계열 대표
- **LightGBM · CatBoost**: 빠른 부스팅 · 범주 변수에 강한 부스팅

범주 변수(`city` · `registered_via`): 코드 숫자에 크기 · 순서 의미가 없으므로 로지스틱 회귀는 원-핫 인코딩, CatBoost는 범주로 지정해 학습. 나머지 트리 모델은 코드 그대로 사용 (트리는 값을 여러 번 나눠 코드별로 구분 가능)

검증 절차: train 7만 명 안에서 5-fold 층화 교차검증(OOF) → Optuna 30회 튜닝 (test 미사용) → OOF로 임계값 결정 (Recall ≥ 0.75) → 최종 1개만 test 3만 명으로 채점

### 4-2. 평가 지표

- **Log Loss**: Kaggle 공식 지표 — 확률의 정확도, 동률 시 판단
- **PR-AUC**: 모델 선정 기준 — 불균형 데이터에서 이탈 클래스 성능을 ROC-AUC보다 잘 드러냄 [2]. 무작위 기준값 = 이탈률 0.066
- **Recall · Precision**: 임계값 적용 후 운영 성능 (KPI)
- **ROC-AUC · Accuracy**: 참고용 — 불균형이라 높게 나옴

### 4-3. 결과 비교

**CatBoost(튜닝) 최종 선정. 부스팅 3종 · 랜덤 포레스트는 PR-AUC 차이가 fold 편차 안이라 동률이고, Log Loss가 가장 낮은 CatBoost를 선택함.**

| 모델 | Log Loss ↓ | PR-AUC ↑ (±fold 표준편차) | Precision (Recall 0.75) | test PR-AUC | 학습 시간 | 판정 |
|---|---|---|---|---|---|---|
| **CatBoost** | **0.1550** | **0.536** (±0.021) | 0.344 | 0.529 | 41초 | **최종** |
| XGBoost | 0.1573 | 0.534 (±0.022) | 0.345 | **0.530** | **2초** | 동률 |
| LightGBM | 0.1612 | 0.531 (±0.023) | **0.345** | 0.529 | 3초 | 동률 (확률 부풀려짐) |
| 랜덤 포레스트 | 0.1562 | 0.530 (±0.024) | 0.340 | 0.528 | 58초 | 동률 |
| 로지스틱 회귀 | 0.1638 | 0.488 (±0.023) | 0.327 | 0.486 | 14초 | 탈락 (기준 모델) |

- 모두 튜닝 후 기준 (로지스틱은 튜닝 효과가 없어 기본 설정)
- 앙상블(상위 2개 가중평균): +0.0014 < 기준 0.01 → 미채택
- LightGBM: 튜닝이 이탈자 가중치를 크게 골라 확률이 실제보다 높게 나옴 → Log Loss 악화

<details>
<summary><b>선정 규칙 · 튜닝 전후 비교</b></summary>

<br>

선정 규칙

1. 모델 종류별 OOF PR-AUC 최고 1개를 후보로 선정
2. 1위와 차이 ≤ 1위의 fold 표준편차 → 동률
3. 동률이면 Log Loss → 속도 → 해석 · 운영 순으로 결정
4. 상위 2개 앙상블이 단독보다 PR-AUC +0.01 이상이면 채택
5. 최종 1개로 test 채점 → 앱 · 제출 (`analysis/final.py`)

| 실험 | Log Loss | PR-AUC | 튜닝 효과 |
|---|---|---|---|
| CatBoost 기본 → 튜닝 | 0.1554 → 0.1550 | 0.535 → 0.536 | +0.001 |
| XGBoost 기본 → 튜닝 | 0.1599 → 0.1573 | 0.515 → 0.534 | +0.018 |
| LightGBM 기본 → 튜닝 | 0.1556 → 0.1612 | 0.530 → 0.531 | +0.001 (확률 악화) |
| 랜덤 포레스트 기본 → 튜닝 | 0.1593 → 0.1562 | 0.518 → 0.530 | +0.012 |
| 로지스틱 기본 → 튜닝 | 0.1638 → 0.1637 | 0.488 → 0.488 | 변화 없음 |

출처: [results/train_set/SUMMARY.md](results/train_set/SUMMARY.md) (`python analysis/compare.py`로 자동 생성)

</details>

<details>
<summary><b>불균형 처리 비교 — 리샘플링 · 가중치를 쓰지 않은 이유</b></summary>

<br>

**데이터를 그대로 두고 임계값으로 조정하는 방식이 가장 좋음.** 리샘플링 · 가중치는 순위 능력(PR-AUC)을 올리지 못하고 확률만 부풀림 (LightGBM 기본, 5-fold OOF, 리샘플링은 fold의 학습 부분에만 적용).

| 방법 | PR-AUC | Log Loss | Precision (Recall 0.80) | 0.5 기준 Precision / Recall |
|---|---|---|---|---|
| **그대로 (채택)** | **0.528** | **0.156** | 0.274 | 0.68 / 0.29 |
| 이탈자 가중치 2배 | 0.528 | 0.163 | 0.275 | 0.55 / 0.46 |
| 이탈자 가중치 14배 (완전 균형) | 0.521 | 0.308 | 0.271 | 0.34 / 0.75 |
| 언더샘플링 (유지자를 이탈자 수로) | 0.490 | 0.410 | 0.264 | 0.29 / 0.78 |
| 오버샘플링 (이탈자 복제) | 0.521 | 0.312 | 0.268 | 0.34 / 0.75 |
| 양쪽 3.5만 명씩 맞춤 | 0.518 | 0.316 | 0.271 | 0.34 / 0.76 |

- 균형을 맞추면 0.5 기준에서 Recall은 오르고 Precision은 떨어짐 → 임계값을 낮춘 것과 같은 효과
- 임계값을 따로 정하는 우리 방식에서는 효과 없음 (Precision 0.264 ~ 0.275로 동일)
- 확률이 부풀려져 Log Loss · 예상 순이익 계산이 틀어짐
- 근거: van den Goorbergh et al. (2022) [9] · Elor & Averbuch-Elor (2022) [10]

</details>

### 4-4. 임계값 선정 · 위험 등급

**임계값 0.10 (OOF Recall 0.75 지점). 이보다 낮추면 추가로 연락하는 회원의 실제 이탈률이 전체 평균(6.6%)과 같아져 모델을 쓰는 의미가 없음.**

| 이탈 확률 구간 | 회원 수 (test) | 구간 내 실제 이탈률 | 판단 |
|---|---|---|---|
| 0.30 이상 | 2,065 | 51% | 고위험 |
| 0.10 ~ 0.30 | 2,381 | 19% | 중위험 (평균의 약 3배) |
| 0.045 ~ 0.10 | 1,275 | **5%** | 평균(6.6%) 이하 → 연락 효과 없음 |
| 0.045 미만 | 24,279 | 2% | 저위험 |

- **효율**: Recall 0.80(임계값 0.045) 대비 연락 인원 23% 감소 (19.1% → 14.8%), Recall은 3.3%p만 감소 (0.798 → 0.765)
- **손익분기**: 연락 1건이 이익인 조건 = 이탈 확률 × 회복률 × 월 요금 × 유지 개월 > 1인당 비용. 앱 기본 가정(회복률 20% · NT$149 · 6개월)에서 임계값 0.10 = 1인당 NT$17까지 이익 → 메시지 · 푸시 같은 저비용 대응 기준
- **확률 신뢰도**: 예측 평균 6.7% vs 실제 6.6% → 확률을 그대로 비용 계산에 써도 됨

| 위험 등급 | 기준 (이탈 확률) | 회원 비율 | 실제 이탈률 | 전체 이탈자 중 | 대응 |
|---|---|---|---|---|---|
| 고위험 | 0.32 이상 (Recall 0.5 지점) | 6.4% | 52.5% | 50.6% | 쿠폰 등 비용 큰 대응 (NT$57까지 이익) |
| 중위험 | 0.10 이상 (최종 임계값) | 8.5% | 20.1% | 25.8% | 안내 · 추천 메시지 |
| 저위험 | 0.10 미만 | 85.2% | 1.8% | 23.5% | 대응 없음 |

- **KPI**: test Recall 0.765 · Precision 0.340 → 목표(Recall 0.75) 달성
- **Top-decile lift 6.5**: 상위 10%에 연락하면 이탈자 65% 포착 [3]

SHAP 상위 변수 [5]

1. `last_ok_renew`: 1이면 이탈 감소 — 자동 갱신을 켜 둔 회원은 거의 남음
2. `secs_30d_sum`: 많을수록 감소 — 최근 한 달 많이 들은 회원
3. `tx_cnt`: 많을수록 감소 — 오래 결제한 충성 회원
4. `daily_plan_price`: 높을수록 증가 — 가격 부담
5. `registered_via`: 가입 경로별 차이 (경로 4 · 3에서 이탈 높음)

### 4-5. 기준일 설정 · 누수 점검

**변수 기준일을 공식 라벨 코드와 같은 2017-01-31로 설정함.** 처음에는 2/28로 잡아 2월 만료 회원의 2월 갱신 결제(= 정답)와 만료 후 청취 기록이 변수에 섞였고, 이를 찾아 수정함 [8].

| 점검 | 기준일 2/28 (수정 전) | 기준일 1/31 (수정 후) |
|---|---|---|
| `last_ok_renew` 단독 AUC | 0.933 | 0.822 |
| `days_since_last_log` 단독 AUC | 0.71 | 0.53 |
| 최종 모델 OOF PR-AUC | 0.838 | 0.536 |
| Recall 0.80일 때 Precision | 0.70 | 0.28 |
| Kaggle Log Loss (Private) | 0.124 | **0.110** |

- 수정 전 높은 점수는 정답 정보가 섞인 결과 → 수정 후 점수가 실제 운영 성능
- 2월 만료 회원 중 2월에 정상 결제한 회원의 이탈률 1.3% vs 결제 없는 회원 29.8% → 2월 결제가 곧 정답
- 수정 전 결과 기록: `archive/sample_set_before_leak_fix/` · 점검 과정: [reports/2_leak_check.ipynb](reports/2_leak_check.ipynb)

---

## 5. 시스템 화면

**메뉴 5개: 현황 파악 → 위험 회원 → 원인 → 대응 순서로 구성함.**

<!-- 배포 후 아래 링크 교체 -->
- **Live Demo**: (배포 예정)
- **페이지별 안내**: [docs/APP_GUIDE.md](docs/APP_GUIDE.md)

| 메뉴 | 질문 | 내용 |
|---|---|---|
| 01 이탈 현황 | 지금 상황은? | 전체 이탈률 · 위험 등급별 규모 · 주요 이탈 신호 |
| 02 위험 회원 관리 | 누가, 왜 위험한가? | 위험 회원 목록 · 회원 상세 진단 (원인 상위 3개 · What-if) |
| 03 원인 · 패턴 분석 | 어떤 패턴에서 이탈하나? | 결제 · 청취 패턴별 실제 이탈률 · 영향 변수 |
| 04 리텐션 전략 · 캠페인 | 누구에게 무엇을, 몇 명까지? | 원인별 대응 · 메시지 생성 · 예산별 예상 순이익 |
| 05 모델 관리 | 숫자의 근거는? | 모델 성능 비교 · 최종 모델 평가 · 선정 근거 |

<details>
<summary><b>화면 미리보기</b></summary>

<br>

<!-- 스크린샷을 docs/images/에 저장한 뒤 각 img 줄 앞뒤의 주석 표시를 지우기 -->

**01 이탈 현황**
<!-- <img src="docs/images/app_01_dashboard.png" width="100%"> -->

**02 위험 회원 관리**
<!-- <img src="docs/images/app_02_risk.png" width="100%"> -->

**03 원인 · 패턴 분석**
<!-- <img src="docs/images/app_03_patterns.png" width="100%"> -->

**04 리텐션 전략 · 캠페인**
<!-- <img src="docs/images/app_04_campaign.png" width="100%"> -->

**05 모델 관리**
<!-- <img src="docs/images/app_05_models.png" width="100%"> -->

</details>

<details>
<summary><b>화면 숫자의 종류 · 앱 파일 구성</b></summary>

<br>

- **실측**: 데이터 정답 그대로 — 전체 이탈률, 패턴별 이탈률
- **예측**: 최종 모델의 test 회원 이탈 확률 — 위험 등급, 회원별 확률
- **해석**: SHAP으로 확률을 올리고 내린 요인 (%p) — 주요 원인
- **가정**: 사람이 정한 값 — 1인당 비용, 회복률, 예상 순이익

| 파일 | 역할 |
|---|---|
| `app/app.py` | 메뉴 · 공통 틀 · 사이드바 |
| `app/core.py` | 데이터 · SHAP · 변수 표시 이름 · 원인 묶음 · 대책 |
| `app/predict.py` | 최종 모델 불러와 예측 |
| `app/ai_message.py` | 리텐션 메시지 생성 · 점검 · 발송 기록 (CRM 미연동) |
| `app/views/` | 메뉴별 화면 |

</details>

---

## 6. 실행 방법

```bash
git clone https://github.com/SKNETWORKS-FAMILY-AICAMP/SKN38-2nd-2Team.git
cd SKN38-2nd-2Team
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # Python 3.10 ~ 3.12
```

1. 공유 드라이브의 `train_set.csv`를 `data/` 폴더에 저장
2. 앱 실행: `python -m streamlit run app/app.py` (`python -m`을 붙여야 가상환경의 streamlit이 실행됨)

<details>
<summary><b>모델 학습 · 비교 · 제출 명령 · 폴더 구조</b></summary>

<br>

| 순서 | 명령 | 결과 |
|---|---|---|
| 1 | `python models/{모델}.py --no-tune` → `python models/{모델}.py` | 기본 · 튜닝 점수 (`1_scores/`) |
| 2 | `python analysis/compare.py` | 비교표 · 추천 모델 (`SUMMARY.md`) |
| 3 | `python analysis/final.py --model {이름}` | 최종 모델 · test 점수 → 앱 반영 |
| 4 | `python analysis/shap_report.py --model {이름}` | SHAP 그림 |
| 5 | `python analysis/kaggle_submit.py --model {이름}` | Kaggle 제출 파일 (907,471명, 기준일 2017-03-31) |

모델: `logreg` · `rf` · `xgb` · `lgbm` · `cat` · 리허설: `--dry`

```
SKN38-2nd-2Team/
├── data/            변수 생성 코드 (데이터 파일은 공유 드라이브)
├── common/          팀 공통 기준 (분할 · CV · 지표 · 학습 절차)
├── models/          모델 정의 (logreg · rf · xgb · lgbm · cat)
├── experiments/     모델별 실험 노트북 (담당자별)
├── notebooks/       파이프라인 통합 실행
├── reports/         분석 노트북 모음 (EDA · 누수 점검 · 변수 분석 · 학습 · 지표 · 최종 평가)
├── analysis/        비교 · 최종 선정 · SHAP · 오분류 · Kaggle 제출
├── results/train_set/   점수 · 비교표 · 최종 모델 · SHAP
├── archive/         누수 수정 전 결과 기록 (앱 · 학습에 쓰지 않음)
├── app/             Streamlit 앱
└── docs/            FEATURES · MODELING · APP_GUIDE · COLLABORATION
```

- 분석 노트북 안내: [reports/README.md](reports/README.md)
- 변수 정의서: [docs/FEATURES.md](docs/FEATURES.md)
- 모델 실험 방법: [docs/MODELING.md](docs/MODELING.md)
- 팀 작업 규칙: [docs/COLLABORATION.md](docs/COLLABORATION.md)

</details>

---

## 7. 한계 · 개선 방향

- **표본**: 전체 99만 명 중 10만 명만 사용 → 전체 회원으로 확장 학습
- **놓친 이탈자**: 놓친 이탈자의 98%가 자동 갱신을 켜 둔 회원 → 결제 실패 · 카드 만료 등 행동 기록에 안 남는 이유로 이탈 추정. 결제 실패 이력 · 고객 문의 등 새 정보 필요
- **청취 변수 약함**: 기준일 수정 후 청취 변수 단독 AUC 0.51 ~ 0.55 → 과거 이탈 이력 등 결제 이력 변수 보강
- **캠페인 효과**: 쿠폰을 받으면 실제로 남는지는 모델이 알 수 없음 → 실제 적용 시 A/B 테스트
- **순서 정보**: 30일 청취를 합계 · 평균으로 요약해 날짜별 흐름은 버림 → 순서를 쓰는 딥러닝 (RNN · 1D-CNN). 단 표 데이터에선 트리 모델이 대체로 우세 [7]
- **시점**: 2017년 데이터 → 최신 데이터로 재학습

### 트러블슈팅

**개발 중 발생한 주요 문제와 조치. 전체 기록은 [학습 결과서 2-9](docs/training_report.md#2-9-트러블슈팅).**

<details>
<summary><b>문제 · 원인 · 조치</b></summary>

<br>

| 문제 | 원인 | 조치 |
|---|---|---|
| 내부 PR-AUC 0.83인데 Kaggle 점수 부진 | 기준일 2/28 → 정답 기간 결제가 변수에 포함 (누수) | 기준일 1/31로 수정 → PR-AUC 0.53 · Kaggle 0.124 → 0.110 |
| 앱에 수정 전 데이터가 선택지로 노출 | 앱이 `results/*/3_final` 폴더를 모두 탐색 | 수정 전 결과를 `archive/`로 이동 |
| 병합 후 임계값 기준 · CatBoost 범주 처리 되돌림 | 이전 버전 공통 파일로 덮어쓴 커밋 | 공통 설정 복구 후 CatBoost · LightGBM 재학습 |
| CatBoost 범주 변수 오류 | 범주 코드가 실수(1.0)로 저장 | 파이프라인에서 정수 변환 후 범주 지정 |
| LightGBM 튜닝 후 Log Loss 악화 | 튜닝이 이탈자 가중치 선택 → 확률 부풀림 | 선정 기준을 PR-AUC로, Log Loss는 동률 판단용 |

</details>

---

## 8. 팀 소개

<!-- 프로필 사진은 GitHub 아바타 자동 표시. 이현지 님 GitHub 아이디 받으면 USERNAME 세 곳 교체 -->

| <img src="https://github.com/yejun-kim-dev.png" width="90"> | <img src="https://github.com/airnsie-sudo.png" width="90"> | <img src="https://github.com/g3gogogo.png" width="90"> | <img src="https://github.com/USERNAME.png" width="90"> | <img src="https://github.com/aristotle1160.png" width="90"> |
|:---:|:---:|:---:|:---:|:---:|
| **김예준** | **한기현** | **노지훈** | **이현지** | **이승화** |
| [@yejun-kim-dev](https://github.com/yejun-kim-dev) | [@airnsie-sudo](https://github.com/airnsie-sudo) | [@g3gogogo](https://github.com/g3gogogo) | [@USERNAME](https://github.com/USERNAME) | [@aristotle1160](https://github.com/aristotle1160) |
| PM · 모델 통합 | 모델링 · 학습 결과서 | 데이터 · 모델링 | 전처리 · EDA | 앱 · 발표 |
| XGBoost · 랜덤 포레스트<br>모델 비교 · 최종 선정<br>Kaggle 제출 | 로지스틱 회귀<br>인공지능 학습 결과서 | 데이터 수집 · 전처리 · EDA<br>LightGBM · CatBoost | 전처리 · EDA 보조<br>데이터 전처리 결과서 | Streamlit 설계 · 개발<br>발표 자료 |

---

## 9. 참고 문헌

<details>
<summary><b>근거 문헌 10편</b></summary>

<br>

1. Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS. — 분석 프로세스 구성
2. Saito, T. & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3). — PR-AUC
3. Neslin, S. A. et al. (2006). Defection detection: Measuring and understanding the predictive accuracy of customer churn models. *Journal of Marketing Research*, 43(2). — Top-decile lift
4. Verbeke, W. et al. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research*, 218(1). — 이익 기반 평가
5. Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*. — SHAP
6. Little, R. J. A. & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley. — 결측 처리
7. Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on tabular data? *NeurIPS Datasets and Benchmarks*. — 트리 vs 딥러닝
8. Kaufman, S. et al. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM TKDD*, 6(4). — 누수 정의
9. van den Goorbergh, R. et al. (2022). The harm of class imbalance corrections for risk prediction models. *JAMIA*, 29(9). — 리샘플링의 확률 왜곡
10. Elor, Y. & Averbuch-Elor, H. (2022). To SMOTE, or not to SMOTE? *arXiv:2201.08528*. — 강한 분류기에서 균형 맞추기 효과 없음

</details>
