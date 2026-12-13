<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo_dark.png">
  <img src="docs/images/logo_light.png" alt="StayTune - 구독형 음악 서비스 고객 이탈 예측 분석 시스템" width="420">
</picture>

<br>

**구독 만료를 앞둔 회원 중 다음 달 떠날 회원을 미리 찾고, 이유와 대응까지 한 화면에서 제시하는 리텐션 의사결정 시스템**

<!-- 배포 후 Live Demo 링크 교체 -->
[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?logo=streamlit&logoColor=white)](#5-시스템-화면)
![Python](https://img.shields.io/badge/Python-3.10~3.12-3776AB?logo=python&logoColor=white)
[![Kaggle](https://img.shields.io/badge/Kaggle-KKBox_Churn-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge)

<br>

| 분석 회원 | 핵심 변수 | 전체 이탈률 | 최종 선정 모델 | 테스트 성능 (N=30,000) | 우선 관리 집중도 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **100,000명** | **22개** | **6.6%** | **CatBoost** | **Recall 0.765 · Precision 0.340 · PR-AUC 0.529** | **상위 14.8% 연락 시 이탈자 75.7% 포착** |

</div>

<br>

> **Executive Summary (핵심 성과 요약)**
> - **타깃팅 효율 극대화**: 고·중위험군 `상위 14.8%(4,446명)`만 집중 관리해도 전체 예상 이탈자의 `75.7%`를 포착(무작위 대비 `5.1배`, 상위 10% 기준 `6.5배` Lift)합니다.
> - **엄격한 누수 차단 및 모델 검증**: 공식 라벨 기준일(`2017-01-31`)을 준수해 데이터 누수를 원천 차단했으며, 5종 알고리즘 교차검증 결과 `CatBoost`가 **OOF PR-AUC 0.536(무작위 기준선 0.066 대비 8.1배)** 및 최저 Log Loss(`0.1550`)를 기록했습니다.
> - **실무 완결형 의사결정 앱**: 단순 확률 예측을 넘어 개별 회원 SHAP 원인 분해, What-If 시뮬레이션, 원인별 맞춤 메시지 생성 및 채널별 순이익(EMP) 최적 타깃 범위 산출까지 5단계 Streamlit 대시보드로 구현했습니다.

---

## 1. 프로젝트 개요

### 배경
구독형 스트리밍 서비스는 신규 고객 유치보다 기존 구독자 유지 비용이 훨씬 낮습니다. 만료 전 이탈 징후를 조기에 포착하면 쿠폰이나 맞춤 안내로 이탈을 방어할 수 있습니다.

- **데이터 선정**: KKBox(대만 최대 음원 스트리밍)가 Kaggle에 공개한 실제 구독 데이터로, 결제·청취·회원 정보가 결합되어 행동 기반 분석에 적합함
- **정답 기준**: 이탈 정의가 공식 라벨 코드(`WSDMChurnLabeller.scala`)로 공개되어 재현 가능함
- **데이터 규모**: 원본 회원 99만 명 · 결제 2,100만 건 · 청취 기록 4억 행(30GB) → 대용량 처리 및 층화 표본 설계 적용

### 이탈 정의
**이탈 = 구독 만료 후 30일 안에 유효한 갱신 결제가 없음** (단순 미접속이나 해지 요청과 구분됨)

- `is_churn = 1`: 2017년 2월 만료 후 30일 안에 재구독하지 않음 — `6,597명 (6.6%)`
- `is_churn = 0`: 30일 안에 재구독 완료 — `93,403명 (93.4%)`

### 목표 · KPI
**이탈자를 최대한 포착하되, 모델이 무작위보다 유의미하게 높은 정확도를 보이는 범위까지만 마케팅 비용을 집행함** [4]. (근거: [4-4. 임계값 선정 · 위험 등급](#4-4-임계값-선정--위험-등급))

| 구분 | 지표 | 목표 | 선정 근거 |
|---|---|---|---|
| 모델 | **Recall** | `0.75 이상` | 놓친 이탈자(매출 손실) 최소화 |
| 모델 | **Precision** | Recall 0.75에서 최대화 | 불필요한 쿠폰 · 발송 비용 낭비 방지 |
| 모델 선정 | **PR-AUC** | 후보 모델 중 최고 | 이탈률 6.6% 불균형 데이터 변별력 평가 [2] |
| 외부 비교 | **Log Loss** | 후보 모델 중 최저 | 예측 확률 보정력(Calibration) 및 Kaggle 공식 지표 |
| 비즈니스 | **Top-decile Lift** | 최대화 | 상위 10% 연락 시 무작위 대비 이탈자 포착 배수 [3] |
| 비즈니스 | **예상 순이익** | `양수 (+)` | 회복 구독 매출 − 캠페인 발송·혜택 비용 [4] |

---

## 2. 시스템 구성

```mermaid
flowchart LR
    A[Kaggle 원본<br>4개 테이블 · 30GB] --> B[변수 생성<br>data/]
    B --> C[표본 10만 명<br>변수 22개]
    C --> D[모델 5종 학습 · 튜닝<br>models/ · common/]
    D --> E[비교 · 최종 선정<br>analysis/]
    E --> F[Streamlit 5단계 앱<br>app/]
    E --> G[Kaggle 제출]