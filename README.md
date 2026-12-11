<div align="center">

# 🎧 StayTune

**KKBox 음원 구독 데이터 기반 고객 이탈 예측 · 리텐션 의사결정 시스템**

구독 만료를 앞둔 회원 중 **다음 달 떠날 회원을 미리 찾고**, 왜 위험한지와 어떤 대응을 할지까지 한 화면에서 보여 줍니다.

<!-- 배포 후 Live Demo 링크 교체 -->
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?logo=streamlit&logoColor=white)](#6-시스템-화면)
![Python](https://img.shields.io/badge/Python-3.10~3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1-006600)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-9ACD32)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-FFCC00)

| 회원 | 변수 | 이탈률 | 모델 성능 (OOF) | Kaggle |
|:---:|:---:|:---:|:---:|:---:|
| 100,000명 | 22개 (파생 20 · 원본 2) | 6.6% | PR-AUC **0.838** · Recall **0.80** · Precision **0.70** | Log Loss **0.12384** |

</div>

> ⚠️ 현재 수치는 **누수 수정 전 데이터 기준**입니다. 기준일 재설정 후 전 모델을 다시 학습할 예정입니다 → [누수 검증](#5-5-누수-검증)

<br>

## 📑 목차

1. [프로젝트 소개](#1-프로젝트-소개) — 배경 · 목표 · 주요 기능
2. [팀 소개](#2-팀-소개)
3. [기술 스택 · 시스템 구성](#3-기술-스택--시스템-구성)
4. [데이터](#4-데이터) — 출처 · EDA · 전처리 · 피처 엔지니어링
5. [모델링 · 평가](#5-모델링--평가) — 지표 · 결과 비교 · 해석 · 누수 검증
6. [시스템 화면](#6-시스템-화면) — Streamlit 메뉴 5개
7. [실행 방법](#7-실행-방법)
8. [한계 · 개선 방향](#8-한계--개선-방향)
9. [참고 문헌](#9-참고-문헌)

---

## 1. 프로젝트 소개

### 배경 — 왜 이 데이터인가

| 관점 | 내용 |
|---|---|
| **비즈니스 문제** | 구독 서비스는 신규 고객 확보보다 **기존 고객 유지 비용이 훨씬 낮음** → 떠날 회원을 미리 알면 쿠폰 · 안내로 붙잡을 수 있음 |
| **데이터 선정** | KKBox(대만 최대 음원 스트리밍)가 Kaggle에 공개한 실제 구독 데이터 · **결제 · 청취 · 회원** 3가지 관점이 모두 있어 행동 기반 분석 가능 |
| **정답의 명확성** | 이탈 정의가 공식 라벨 코드(`WSDMChurnLabeller.scala`)로 공개됨 → 기준이 분명하고 재현 가능 |
| **규모** | 회원 99만 명 · 결제 2,100만 건 · 청취 기록 4억 행 (30GB) → 대용량 처리 · 표본 설계 |

### 이탈 정의

> 구독 만료 후 **30일 안에 유효한 새 결제(갱신)가 없으면 이탈**. 단순 미접속이나 해지 요청과 다름.

| 값 | 의미 | 표본 |
|---|---|---|
| `is_churn = 1` | 2017년 2월 만료 후 30일 안에 재구독 안 함 | 6,597명 (6.6%) |
| `is_churn = 0` | 30일 안에 재구독 | 93,403명 (93.4%) |

### 목표 · KPI

| 구분 | 목표 | 기준 | 근거 |
|---|---|---|---|
| 모델 | 실제 이탈자를 놓치지 않기 | **Recall ≥ 0.80** | 놓친 이탈자(매출 손실)가 헛경보(쿠폰 비용)보다 비쌈 📎[4] |
| 모델 | 헛경보 줄이기 | Recall 0.80에서 **Precision 최대** | 쿠폰 낭비 최소화 |
| 모델 | 모델 선정 | **PR-AUC** | 이탈 6.6% 불균형 데이터에 적합 📎[2] |
| 모델 | 외부 비교 | **Log Loss** | Kaggle 공식 지표 |
| 비즈니스 | 적은 연락으로 많은 이탈자 포착 | **Top-decile lift** (상위 10% 연락 시 무작위 대비 배수) | 이탈 예측 업계 표준 📎[3] |
| 비즈니스 | 캠페인 손익 | 예상 순이익 = 회복 매출 − 캠페인 비용 | 이익 기반 평가 📎[4] |

### 주요 기능

| 기능 | 설명 |
|---|---|
| 🔍 **이탈 위험 예측** | 회원별 이탈 확률 → 고 · 중 · 저위험 등급 |
| 🧭 **원인 설명** | SHAP으로 회원마다 확률을 올린 요인 TOP 3 표시 |
| 🔁 **What-if 진단** | 청취량 · 요금제 등을 바꾸면 위험도가 어떻게 변하는지 재예측 |
| 💬 **리텐션 메시지** | 원인에 맞는 대응 · 메시지 초안 생성 (Claude API, 없으면 규칙 템플릿) |
| 💰 **캠페인 예산** | 비용 · 회복률 가정으로 대상 인원과 예상 순이익 계산 |

---

## 2. 팀 소개

<!-- 프로필 사진 = GitHub 아바타 자동 표시. 이현지 님 GitHub 아이디 받으면 USERNAME 두 곳 교체 -->

| <img src="https://github.com/yejun-kim-dev.png" width="100"> | <img src="https://github.com/airnsie-sudo.png" width="100"> | <img src="https://github.com/g3gogogo.png" width="100"> | <img src="https://github.com/USERNAME.png" width="100"> | <img src="https://github.com/aristotle1160.png" width="100"> |
|:---:|:---:|:---:|:---:|:---:|
| **김예준** | **한기현** | **노지훈** | **이현지** | **이승화** |
| [@yejun-kim-dev](https://github.com/yejun-kim-dev) | [@airnsie-sudo](https://github.com/airnsie-sudo) | [@g3gogogo](https://github.com/g3gogogo) | [@USERNAME](https://github.com/USERNAME) | [@aristotle1160](https://github.com/aristotle1160) |
| PM · 모델 통합 | 모델링 · 학습 결과서 | 데이터 · 모델링 | 전처리 · EDA | 앱 · 발표 |
| XGBoost · 랜덤 포레스트<br>모델 비교 · 최종 선정<br>Kaggle 제출 | 로지스틱 회귀 (기준 모델)<br>인공지능 학습 결과서 | 데이터 수집 · 전처리 · EDA<br>LightGBM · CatBoost | 전처리 · EDA 보조<br>데이터 전처리 결과서 | Streamlit 화면 설계 · 개발<br>발표 자료 구성 |

---

## 3. 기술 스택 · 시스템 구성

| 분류 | 사용 기술 |
|---|---|
| 언어 · 데이터 | Python 3.12 · pandas · NumPy · PyArrow |
| 모델 | scikit-learn (로지스틱 · 랜덤 포레스트 · MLP) · XGBoost · LightGBM · CatBoost |
| 튜닝 · 해석 | Optuna · SHAP |
| 시각화 · 앱 | Matplotlib · Altair · Streamlit |
| 협업 | GitHub (브랜치 · PR) · Google Drive (데이터 공유) |

```mermaid
flowchart LR
    A[Kaggle 원본<br>4개 테이블 · 30GB] --> B[변수 생성<br>data/data_load.py]
    B --> C[표본 10만 명<br>sample_set.csv]
    C --> D[모델 5종 학습 · 튜닝<br>models/ · common/]
    D --> E[비교 · 최종 선정<br>analysis/]
    E --> F[Streamlit 앱<br>app/]
    E --> G[Kaggle 제출<br>kaggle_submit.py]
```

---

## 4. 데이터

### 4-1. 출처 · 구성

**Kaggle [WSDM - KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge)**

| 테이블 | 내용 | 규모 | 사용 |
|---|---|---|---|
| `train.csv` | 회원별 이탈 정답 | 99만 명 | 정답 라벨 |
| `transactions.csv` | 결제 · 갱신 거래 | 2,100만 행 | 결제 변수 6개 |
| `user_logs.csv` | 일별 청취 기록 | 4억 행 (30GB) | 청취 변수 13개 |
| `members_v3.csv` | 가입 정보 | 677만 명 | 회원 변수 3개 |

- **기준일 2017-02-28**: 이날까지의 결제 · 청취 기록만 사용 (가입 기간은 2017-03-01 기준)
- **표본**: 회원 정보가 있는 회원 중 **10만 명 층화 추출** (이탈률 6.6% 유지) · train 7만 / test 3만 (7:3 층화 분할)
- 데이터 파일은 Kaggle 약관 · 용량 때문에 공유 드라이브로 관리 (git 제외)

### 4-2. EDA 핵심 발견

| # | 발견 | 수치 | 이후 처리 |
|---|---|---|---|
| 1 | 클래스 불균형 | 이탈 6.6% : 유지 93.4% | PR-AUC로 평가 · 층화 분할 |
| 2 | 품질 불량 컬럼 | `gender` 결측 65% · `bd`(나이) 이상값 67% | 변수에서 제외 |
| 3 | 청취 공백 ↑ → 이탈 ↑ | 마지막 청취 후 0일 3.0% → 8~30일 **23.6%** | `days_since_last_log` |
| 4 | 요금제 기간별 이탈 차이 | 8~30일(월정액) 5.2% vs 7일 이하 **82.7%** | `last_plan_days` |
| 5 | 가입 경로별 이탈 차이 | 경로 7: 3.1% vs 경로 4: **17.4%** | `registered_via` |
| 6 | 비정상적으로 강한 변수 | `last_ok_renew` 단독 AUC **0.93** | [누수 검증](#5-5-누수-검증) |

<details>
<summary><b>EDA 상세 (상관 · 단독 구분력)</b></summary>

<br>

| 발견 | 수치 | 처리 |
|---|---|---|
| 기간만 다른 청취 변수끼리 상관 높음 | ρ 0.83 ~ 0.95 (7일 합 · 7일 평균 0.95) | 유지, 모델별 제외 실험 (`DROP`) |
| 끝까지 들은 비율 ↔ 25% 미만 비율 | ρ −0.90 | 유지 |
| 단독 구분력 거의 없음 | `is_discounted` AUC 0.50 · `ratio_25` 0.51 | 제외 후보 |
| 이탈자 중앙값이 유지자보다 낮은 변수 | 결제 수 9 vs 17 · 최근 7일 청취 0초 vs 13,238초 | 결제 이력 · 최근 청취가 핵심 신호 |

그림 · 표 생성: [notebooks/eda_report.ipynb](notebooks/eda_report.ipynb) → `results/sample_set/0_eda/`

</details>

### 4-3. 전처리

| 상황 | 처리 | 이유 |
|---|---|---|
| `gender` · `bd` | 변수 제외 | 결측 65% · 이상값 67% |
| 회원 정보가 없는 회원 (11.7%) | 표본에서 제외 | 가입 기간 계산 불가 |
| 결제 · 청취 기록 없음 | **0으로 채움** | "그 행동을 안 함" = 0이 맞음 (결측 자체가 정보 📎[6]) |
| 하루 청취 24시간 초과 · 음수 | 0 ~ 86,400초로 자름 | 기록 오류 |
| 숫자 아닌 열 · 상수 열 · 중복 열 | 학습 직전 자동 제외 (`common/data.py`) | 학습에 쓸모없음 |

→ 최종 데이터 **결측 0개**

### 4-4. 피처 엔지니어링 — 변수 22개

원본은 "결제 1건 = 1줄", "하루 청취 = 1줄"이라 그대로 모델에 넣을 수 없어서, **회원 1명 = 1줄**로 요약했습니다 ([data/data_load.py](data/data_load.py)).

| 그룹 | 개수 | 변수 | 핵심 아이디어 |
|---|:---:|---|---|
| 💳 결제 | 6 | `last_ok_renew` · `tx_cnt` · `cancel_ratio` · `daily_plan_price` · `last_plan_days` · `is_discounted` | 갱신 상태 · 결제 이력 · 가격 |
| 🎵 청취량 | 9 | `secs_7d/14d/30d_sum` · `_mean` · `secs_trend_14d` · `total_day` · `monthly_total_sec_mean` | 최근 얼마나 · 늘었나 줄었나 |
| 🎧 청취 습관 | 4 | `days_since_last_log` · `unique_mean` · `ration_almost` · `ratio_25` | 공백 · 다양성 · 끝까지 듣는지 |
| 👤 회원 | 3 | `tenure_days` · `city` · `registered_via` | 가입 기간 · 지역 · 가입 경로 |

> **파생 20개 · 원본 2개** (`city`, `registered_via`만 원본 그대로). `last_ok_renew`도 파생 변수입니다. 원본의 `is_auto_renew`와 `is_cancel` 두 컬럼을 "마지막 결제 기준, 자동갱신 켜짐 **그리고** 해지 아님"으로 조합해 만들었습니다 ([data_load.py:130](data/data_load.py#L130)).

<details>
<summary><b>📋 전체 변수 표 — 구분 · 유형 · 원본 컬럼 · 계산식</b></summary>

<br>

**유형**: 원본 그대로 · 마지막 값(결제마다 있는 값을 마지막 1건으로 줄인 집계형) · 조건 조합 · 나눗셈 · 개수 · 비율 · 기간 집계 · 기간 차이 · 전체 평균 · 날짜 계산

| 그룹 | 변수 | 구분 | 유형 | 원본 컬럼 | 계산식 | 단위 | 단독 AUC |
|---|---|---|---|---|---|---|---|
| 결제 | `last_ok_renew` | 파생 | 조건 조합 | `is_auto_renew` · `is_cancel` | 마지막 결제가 자동갱신 1 **그리고** 해지 0 → 1 | 0/1 | 0.93 ⚠️ |
| 결제 | `tx_cnt` | 파생 | 개수 | 결제 행 | 회원별 결제 건수 | 건 | 0.69 |
| 결제 | `cancel_ratio` | 파생 | 비율 | `is_cancel` | 해지 결제 수 ÷ 전체 결제 수 | 0~1 | 0.63 |
| 결제 | `daily_plan_price` | 파생 | 나눗셈 | `plan_list_price` · `payment_plan_days` | 마지막 결제 정가 ÷ 요금제 기간 | NT$/일 | 0.57 |
| 결제 | `last_plan_days` | 파생 | 마지막 값 | `payment_plan_days` | 거래일 · 만료일 순 정렬 후 마지막 결제의 요금제 기간 | 일 | 0.57 |
| 결제 | `is_discounted` | 파생 | 조건 조합 | `actual_amount_paid` · `plan_list_price` | 실결제액 < 정가인 결제가 1건 이상 → 1 | 0/1 | 0.50 |
| 청취량 | `secs_7d_sum` · `14d` · `30d` | 파생 | 기간 집계 | `total_secs` · `date` | 기준일로부터 7 · 14 · 30일 이내 청취 시간 합 | 초 | 0.71 · 0.69 · 0.62 |
| 청취량 | `secs_7d_mean` · `14d` · `30d` | 파생 | 기간 집계 | `total_secs` · `date` | 같은 기간, 청취한 날 하루 평균 | 초 | 0.71 · 0.68 · 0.58 |
| 청취량 | `secs_trend_14d` | 파생 | 기간 차이 | `total_secs` · `date` | 최근 14일 합 − 직전 14일 합 (음수 = 최근에 덜 들음) | 초 | 0.61 |
| 청취량 | `total_day` | 파생 | 개수 | `date` | 청취 기록이 있는 날 수 | 일 | 0.55 |
| 청취량 | `monthly_total_sec_mean` | 파생 | 전체 평균 | `total_secs` | 전체 청취 시간 ÷ `total_day` (이름과 달리 **일평균**) | 초 | 0.52 |
| 습관 | `days_since_last_log` | 파생 | 날짜 계산 | `date` | 기준일 − 마지막 청취일 | 일 | 0.71 |
| 습관 | `unique_mean` | 파생 | 전체 평균 | `num_unq` | 청취한 날 평균 고유 곡 수 | 곡 | 0.53 |
| 습관 | `ration_almost` | 파생 | 비율 | `num_25` ~ `num_100` | 일별 (`num_985` + `num_100`) ÷ 전체 재생 곡 수의 평균 | 0~1 | 0.51 |
| 습관 | `ratio_25` | 파생 | 비율 | `num_25` ~ `num_100` | 일별 `num_25` ÷ 전체 재생 곡 수의 평균 | 0~1 | 0.51 |
| 회원 | `tenure_days` | 파생 | 날짜 계산 | `registration_init_time` | 2017-03-01 − 가입일 | 일 | 0.52 |
| 회원 | `city` | **원본** | 원본 그대로 | `city` | 그대로 (범주) | 코드 | 0.57 |
| 회원 | `registered_via` | **원본** | 원본 그대로 | `registered_via` | 그대로 (범주) | 코드 | 0.54 |

- 단독 AUC = 변수 하나로 이탈자를 가르는 힘 (0.5 = 무작위 · 1.0 = 완벽)
- 사용하지 않은 원본 컬럼: `gender` · `bd` (품질 불량), `payment_method_id` (코드 종류가 많고 의미 불명확)

</details>

---

## 5. 모델링 · 평가

### 5-1. 모델 · 검증 방법

| 모델 | 담당 | 선택 이유 |
|---|---|---|
| 로지스틱 회귀 | 한기현 | **기준 모델** (단순 · 해석 쉬움) |
| 랜덤 포레스트 | 김예준 | 배깅 계열 대표 |
| XGBoost | 김예준 | 부스팅 계열 대표 |
| LightGBM · CatBoost | 노지훈 | 빠른 부스팅 · 범주 변수에 강한 부스팅 |
| (실험) MLP 딥러닝 | 김예준 | 표 데이터에서 딥러닝 비교 📎[7] |

**모든 모델이 같은 조건** (`common/`): 같은 분할 → train 안 **5-fold 층화 교차검증(OOF)** → Optuna 30회 튜닝 (test 사용 안 함) → OOF로 임계값 결정 (Recall ≥ 0.80) → 최종 1개만 test 채점

### 5-2. 평가 지표

| 순서 | 지표 | 역할 |
|---|---|---|
| 1 | **Log Loss** | Kaggle 공식 지표 · 외부 비교 · 동률 시 판단 |
| 2 | **PR-AUC** | **모델 선정 기준** (불균형 데이터에서 ROC-AUC보다 이탈 클래스 성능을 잘 드러냄 📎[2]) |
| 3 | Recall · Precision · F1 | 임계값 적용 후 운영 성능 (KPI) |
| 4 | ROC-AUC · Accuracy | 참고 (불균형이라 높게 나옴) |

### 5-3. 결과 비교

| 모델 | OOF Log Loss ↓ | OOF PR-AUC ↑ (±fold 표준편차) | Precision (Recall 0.80) | test PR-AUC | 학습 시간 | 판정 |
|---|---|---|---|---|---|---|
| CatBoost | **0.0800** | **0.838** (±0.014) | **0.704** | 0.835 | 7.0초 | 1등 |
| XGBoost | 0.0812 | 0.838 (±0.015) | 0.703 | 0.835 | **1.7초** | 동률 |
| LightGBM | 0.0806 | 0.838 (±0.014) | 0.700 | 0.836 | 7.2초 | 동률 |
| 랜덤 포레스트 | 0.0862 | 0.827 (±0.011) | 0.700 | 0.827 | 9.7초 | 동률 |
| 로지스틱 회귀 | 0.0868 | 0.814 (±0.014) | 0.678 | 0.811 | 3.5초 | 탈락 (기준 모델) |
| (실험) MLP | 0.0819 | 0.831 (±0.016) | 0.691 | 0.829 | 7.9초 | 참고 |

- 부스팅 3종은 PR-AUC가 소수 셋째 자리까지 같아 **동률** → Log Loss · 속도 · 해석 · 운영으로 결정
- 앙상블(상위 2개 가중평균) +0.0008 < 기준 0.01 → 미채택
- 앱에는 현재 `xgb_base` 적용 중 · 재학습 후 최종 확정

<details>
<summary><b>선정 규칙 · 전체 실험 9개 (기본 → 튜닝)</b></summary>

<br>

| 단계 | 규칙 |
|---|---|
| 1 | 모델 종류별 OOF PR-AUC 최고 1개를 후보로 |
| 2 | 1등과 차이 ≤ 1등의 fold 표준편차 → **동률** |
| 3 | 동률이면 Log Loss → 속도 → 해석 · 운영 순으로 결정 |
| 4 | 상위 2개 앙상블이 단독보다 PR-AUC +0.01 이상이면 채택 |
| 5 | 최종 1개로 test 채점 → 앱 · 제출 (`analysis/final.py`) |

| 실험 | OOF Log Loss | OOF PR-AUC | 튜닝 효과 |
|---|---|---|---|
| catboost base → tuned | 0.0806 → 0.0800 | 0.836 → 0.838 | +0.002 |
| xgb base → tuned | 0.0837 → 0.0812 | 0.829 → 0.838 | +0.009 |
| lgbm base → tuned | 0.0811 → 0.0806 | 0.836 → 0.838 | +0.002 |
| logreg base → tuned | 0.0868 → 0.0869 | 0.814 → 0.813 | 변화 없음 |
| rf base | 0.0862 | 0.827 | 튜닝 예정 |

출처: [results/sample_set/SUMMARY.md](results/sample_set/SUMMARY.md) (`python analysis/compare.py`로 자동 생성)

</details>

### 5-4. 해석 · KPI 달성

앱 적용 모델 `xgb_base`, test 30,000명 기준

| SHAP 순위 📎[5] | 변수 | 방향 | 해석 |
|---|---|---|---|
| 1 | `last_ok_renew` | 1이면 이탈 ↓ | 자동갱신 유지 (⚠️ 누수로 영향 과장) |
| 2 | `tx_cnt` | 많을수록 ↓ | 오래 결제한 충성 회원 |
| 3 | `days_since_last_log` | 길수록 ↑ | 청취 공백 = 이탈 신호 |
| 4 | `daily_plan_price` | 높을수록 ↑ | 가격 부담 가능성 |
| 5 | `cancel_ratio` | 높을수록 ↑ | 해지 경험 |

| 위험 등급 | 기준 (이탈 확률) | 회원 비율 | 실제 이탈률 | 전체 이탈자 중 |
|---|---|---|---|---|
| 🔴 고위험 | ≥ 0.650 | 4.4% | **86.5%** | 58.2% |
| 🟠 중위험 | ≥ 0.237 (최종 임계값) | 3.6% | 42.2% | 23.0% |
| 🟢 저위험 | < 0.237 | 92.0% | 1.3% | 18.7% |

- **Recall 0.813 · Precision 0.667** → KPI(Recall ≥ 0.80) 달성
- **회원 8%(고 · 중위험)에만 연락해 이탈자 81% 포착** · **Top-decile lift 8.75**

### 5-5. 누수 검증

<details open>
<summary><b>⚠️ <code>last_ok_renew</code> 누수 — 발견 · 근거 · 수정 계획</b></summary>

<br>

**원인**: 공식 라벨 코드는 기준일 **1/31**까지의 기록을 쓰고, 그 이후 결제로 정답을 만듭니다. 우리는 기준일을 **2/28**로 잡아 **2월 만료 회원의 2월 갱신 결제(= 정답)** 가 변수에 들어갔습니다. 누수는 변수의 중요도가 아니라 **시점** 문제입니다 📎[8].

| 검증 | 결과 | 의미 |
|---|---|---|
| 같은 회원 99만 명, 기준일만 2/28 → 1/31 | 단독 AUC **0.933 → 0.808** | 차이 0.125 = 정답을 엿본 효과 |
| 3월 만료 회원(train_v2) + 기준일 2/28 | 단독 AUC **0.785** | 누수 없이도 강한 변수 → 삭제가 아니라 **기준일 수정** |
| 2월 만료 회원, 2월 정상 결제 있음 vs 없음 | 이탈률 **1.3%** vs 29.8% | 2월 결제 = 정답 |
| 이 변수 제외하고 학습 | PR-AUC 0.829 → 0.703 | 성능의 상당 부분이 이 변수에 의존 |
| 내부 test vs Kaggle 실제 제출 | Log Loss 0.084 → 0.124 | 내부 점수가 부풀려져 있음 |

**수정 계획**: 변수는 유지하고 기준일만 맞춤 → ① train.csv + 기준일 1/31 (공식 기준) 또는 ② train_v2(3월 만료) + 기준일 2/28 → 전 모델 재학습 → 최종 확정

</details>

---

## 6. 시스템 화면

<!-- 배포 후 아래 링크 교체 -->
🔗 **Live Demo**: (배포 예정) · 페이지별 상세 안내: [docs/APP_GUIDE.md](docs/APP_GUIDE.md)

```
01 이탈 현황 ─► 02 위험 회원 관리 ─► 03 원인 · 패턴 분석 ─► 04 리텐션 전략 · 캠페인
   전체 상황       누가 · 왜 위험한가      어떤 패턴에서 이탈하나      누구에게 무엇을 · 몇 명까지
                                                                         │
05 모델 관리 (관리자) ◄── 위 모든 숫자의 근거가 되는 모델 성능 ───────────────┘
```

<details>
<summary><b>📸 화면 미리보기 (메뉴 5개)</b></summary>

<br>

<!-- 스크린샷을 docs/images/ 에 저장한 뒤 아래 각 img 줄의 주석 표시를 지우기 -->

#### 01 이탈 현황
전체 이탈률 · 위험 등급별 회원 규모 · 주요 이탈 신호
<!-- <img src="docs/images/app_01_dashboard.png" width="100%"> -->

#### 02 위험 회원 관리
위험 회원 목록 → 회원 상세 진단 (이탈 확률 · 원인 TOP 3 · What-if 재예측)
<!-- <img src="docs/images/app_02_risk.png" width="100%"> -->

#### 03 원인 · 패턴 분석
결제 · 청취 패턴별 실제 이탈률 · 모델 영향 변수
<!-- <img src="docs/images/app_03_patterns.png" width="100%"> -->

#### 04 리텐션 전략 · 캠페인
원인별 대응 · 메시지 생성 · 예산별 대상 인원과 예상 순이익
<!-- <img src="docs/images/app_04_campaign.png" width="100%"> -->

#### 05 모델 관리
모델별 성능 비교 · 최종 모델 평가 · 선정 근거
<!-- <img src="docs/images/app_05_models.png" width="100%"> -->

</details>

<details>
<summary><b>숫자의 근거 · 앱 파일 구성</b></summary>

<br>

| 구분 | 의미 | 예 |
|---|---|---|
| 실측 | 데이터 정답 그대로 | 전체 이탈률, 패턴별 이탈률 |
| 예측 | 최종 모델의 test 회원 이탈 확률 | 위험 등급, 회원별 확률 |
| 해석 | SHAP: 확률을 올리고 내린 요인 (%p) | 주요 원인, 영향 변수 TOP |
| 가정 | 사람이 정한 값 | 1인당 비용, 회복률, 예상 순이익 |

| 파일 | 역할 |
|---|---|
| `app/app.py` | 메뉴 · 공통 틀 · 사이드바 |
| `app/core.py` | 데이터 · SHAP · 변수 표시 이름 · 원인 묶음 · 대책 |
| `app/predict.py` | 최종 모델 불러와 예측 |
| `app/ai_message.py` | 리텐션 메시지 생성 · 점검 · 발송 기록 (CRM 미연동, `send_log.json`에 기록만) |
| `app/views/` | 메뉴별 화면 (dashboard · risk_list · diagnose · patterns · action · campaign · models) |

</details>

---

## 7. 실행 방법

```bash
git clone https://github.com/SKNETWORKS-FAMILY-AICAMP/SKN38-2nd-2Team.git
cd SKN38-2nd-2Team
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # Python 3.10 ~ 3.12
```

1. 공유 드라이브의 `sample_set.csv` → `data/` 폴더에 저장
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
| 5 | `python analysis/kaggle_submit.py --model {이름}` | Kaggle 제출 파일 (대상 907,471명, 기준일 2017-03-31) |

모델: `logreg` · `rf` · `xgb` · `lgbm` · `cat` · 리허설: `--dry`

```
SKN38-2nd-2Team/
├── data/            변수 생성 코드 (data_load.py · Sampling.py) ※ 데이터 파일은 공유 드라이브
├── common/          팀 공통 기준 (분할 · CV · 지표 · 학습 절차)
├── models/          모델 정의 (logreg · rf · xgb · lgbm · cat)
├── experiments/     모델별 실험 노트북 (xgb · rf · logreg · lgbm · mlp)
├── notebooks/       EDA 리포트 · 통합 점검
├── analysis/        비교 · 최종 선정 · SHAP · 오분류 · Kaggle 제출
├── results/sample_set/  점수 · 비교표 · 최종 모델 · SHAP · 모델 파일
├── app/             Streamlit 앱
└── docs/            MODELING · APP_GUIDE · COLLABORATION
```

- 모델 실험 방법: [docs/MODELING.md](docs/MODELING.md)
- 팀 작업 규칙 (브랜치 · PR · 파일 관리): [docs/COLLABORATION.md](docs/COLLABORATION.md)

</details>

---

## 8. 한계 · 개선 방향

| 한계 | 내용 | 개선 |
|---|---|---|
| 누수 | 기준일 2/28로 정답 시점 결제가 섞임 | 기준일 재설정 후 재학습 |
| 표본 | 10만 명 · 회원 ID 없음 → 원본과 재연결 불가 | 재생성 때 회원 ID 포함 |
| 놓친 이탈자 | 19%는 활발히 이용하다 이탈 → 행동 변수로 구분 어려움 | 고객 문의 · 가격 변경 등 새 정보 |
| 캠페인 효과 | 쿠폰을 받으면 정말 남는지는 모델이 알 수 없음 | 실제 적용 시 A/B 테스트 |
| 순서 정보 | 30일 청취를 합계 · 평균으로 요약 → 하루하루 흐름은 버림 | 날짜별 순서를 쓰는 딥러닝 (RNN · 1D-CNN) |
| 시점 | 2017년 데이터 | 최신 데이터로 재학습 |

---

## 9. 참고 문헌

<details>
<summary><b>근거 문헌 8편</b></summary>

<br>

1. Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS. — 분석 프로세스 구성
2. Saito, T. & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3). — PR-AUC
3. Neslin, S. A. et al. (2006). Defection detection: Measuring and understanding the predictive accuracy of customer churn models. *Journal of Marketing Research*, 43(2). — Top-decile lift
4. Verbeke, W. et al. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research*, 218(1). — 이익 기반 평가
5. Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*. — SHAP
6. Little, R. J. A. & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley. — 결측 처리
7. Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on tabular data? *NeurIPS Datasets and Benchmarks*. — 트리 vs 딥러닝
8. Kaufman, S. et al. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM TKDD*, 6(4). — 누수 정의

</details>
