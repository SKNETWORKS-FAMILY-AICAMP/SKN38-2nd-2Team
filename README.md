<div align="left">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo_dark.png">
  <img src="docs/images/logo_light.png" alt="StayTune - 구독형 음악 서비스 고객 이탈 예측 분석 시스템" width="250">
</picture>

> **구독 만료를 앞둔 회원 중 다음 달 떠날 회원을 미리 찾고, 이유와 대응까지 한 화면에서 제시하는 리텐션 의사결정 시스템**

[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?logo=streamlit&logoColor=white)](https://staytune.streamlit.app)
[![Preprocessing Report](https://img.shields.io/badge/Docs-%EB%8D%B0%EC%9D%B4%ED%84%B0_%EC%A0%84%EC%B2%98%EB%A6%AC_%EA%B2%B0%EA%B3%BC%EC%84%9C-2EA44F?logo=notion&logoColor=white)](https://app.notion.com/p/KKBox-EDA-00e2147b11e4825eb6b1011d99bcf9d1?source=copy_link)
[![Training Report](https://img.shields.io/badge/Docs-%EC%9D%B8%EA%B3%B5%EC%A7%80%EB%8A%A5_%ED%95%99%EC%8A%B5_%EA%B2%B0%EA%B3%BC%EC%84%9C-0969DA?logo=notion&logoColor=white)](https://app.notion.com/p/KKBox-69e2147b11e4823c9668017a25cd03a5?source=copy_link)
![Python](https://img.shields.io/badge/Python-3.10~3.12-3776AB?logo=python&logoColor=white)
[![Kaggle](https://img.shields.io/badge/Kaggle-KKBox_Churn-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge)
[![Data Drive](https://img.shields.io/badge/Google_Drive-Dataset-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1pX51XgOQD7hLYjhG-cV_QiME3BoKvG5Z?usp=drive_link)

<br>

| 분석 회원 | 변수 | 이탈률 | 최종 모델 | 성능 (test) | 상위 10% 연락 시 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 100,000명 | 22개 | 6.6% | CatBoost | Recall 0.76 · Precision 0.34 · PR-AUC 0.53 | 이탈자 65% 포착 (무작위 대비 6.5배) |

---

## 1. 프로젝트 개요

### 배경 및 문제 정의
> 구독형 음악 스트리밍 서비스 **KKBox**의 실제 구독 데이터(회원 99만 명 · 결제 2,100만 건 · 청취 로그 4억 행, 약 30GB)에서 층화 표본(100,000명)을 구축해 다음 달 이탈 회원을 사전에 예측합니다.

* **이탈 정의 (`WSDMChurnLabeller.scala` 기준):** 구독 만료 후 30일 내 유효한 재구독 결제가 없는 경우 *(단순 미접속·해지 신청과 구분)*
  * **`is_churn = 1` (이탈):** 2017년 2월 만료 후 30일 내 미갱신 — **6,597명 (6.6%)**
  * **`is_churn = 0` (유지):** 30일 내 재구독 완료 — **93,403명 (93.4%)**

### 프로젝트 목표 및 핵심 기능
> **예측(탐지) → 원인 진단 → 리텐션 실행**까지 이어지는 의사결정 대시보드

| 1. 위험 탐지 | 2. 원인 · 시나리오 진단 | 3. 리텐션 실행 |
|:---|:---|:---|
| 회원별 이탈 확률 예측 및<br>🔴 **고** · 🟡 **중** · 🟢 **저위험** 분류 | **SHAP** 이탈 요인 Top 3 분석 및<br>청취·요금제 **What-if** 시뮬레이션 | **Claude API** 맞춤 대응 메시지 생성 및<br>캠페인 예산 · 예상 순이익 산출 |

<details>
<summary><b>세부 평가 지표(KPI) 및 선정 기준 보기</b></summary>
<br>

| 구분 | 핵심 지표 | 목표 기준 | 선정 근거 |
|---|---|---|---|
| **모델 탐지** | Recall / Precision | `Recall ≥ 0.75`에서 Precision 최대화 | 이탈자 매출 손실 방어 및 쿠폰 낭비 최소화 |
| **모델 선정** | PR-AUC | 비교 모델 중 최고치 | 6.6% 불균형 데이터 변별력 평가에 적합 |
| **비즈니스** | Top-decile Lift / 예상 순이익 | 상위 10% 포착 배수 극대화 / 순이익 > 0 | 캠페인 비용 대비 실질 방어 매출 검증 |

</details>

---

## 2. 시스템 구성

<img src="docs/images/architecture.png" width="100%" alt="StayTune 분석 파이프라인">

### 폴더 구조

```text
SKN38-2nd-2Team/
├── data/                # 원본 테이블 병합 · 누수 차단 기준일 집계 · 22개 파생변수 생성
├── common/              # 공통 기준 (데이터 분할 · CV · 평가 지표 · Google Drive 자동 로드)
├── models/              # 5종 모델 정의 및 튜닝 (logreg · rf · xgb · lgbm · cat)
├── analysis/            # 모델 비교 · 최종 선정 · SHAP 산출 · Kaggle 제출
├── results/train_set/   # 모델별 평가 점수 · 비교표 · 최종 CatBoost 모델 · SHAP 결과물
├── reports/             # EDA · 데이터 누수 점검 · 임계값 평가 분석 노트북
├── app/                 # Streamlit 웹 대시보드 (5개 화면 UI 및 리텐션 시뮬레이터)
├── archive/             # 초기 베이스라인 및 실험 아카이브
└── docs/                # 결과서 및 README 이미지 리소스
```

### 기술 스택

| 분류 | 기술 |
|---|---|
| 언어 · 데이터 | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![PyArrow](https://img.shields.io/badge/PyArrow-555555?style=flat-square) |
| 모델 | ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-006600?style=flat-square) ![LightGBM](https://img.shields.io/badge/LightGBM-9ACD32?style=flat-square) ![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=flat-square) |
| 튜닝 · 해석 | ![Optuna](https://img.shields.io/badge/Optuna-2C3E50?style=flat-square) ![SHAP](https://img.shields.io/badge/SHAP-FF0D57?style=flat-square) |
| 시각화 · 앱 | ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square) ![Altair](https://img.shields.io/badge/Altair-1F77B4?style=flat-square) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) |
| 협업 · 문서 | ![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white) ![Google Drive](https://img.shields.io/badge/Google_Drive-4285F4?style=flat-square&logo=googledrive&logoColor=white) ![Notion](https://img.shields.io/badge/Notion-000000?style=flat-square&logo=notion&logoColor=white) |

---

## 3. 데이터

> 📄 **상세 EDA 시각화 및 파생변수 산출식:** [데이터 전처리 결과서 (Notion)](https://app.notion.com/p/KKBox-EDA-00e2147b11e4825eb6b1011d99bcf9d1?source=copy_link)

### 3-1. 데이터 구성 및 분할
원본 4개 테이블을 회원(`msno`) 1명 = 1행 단위로 집계·병합하고, 누수 차단 기준일을 적용해 10만 명(`train_set.csv`)을 층화 추출함.

| 구분 | 핵심 내용 | 상세 기준 |
|---|---|---|
| **원본 출처** | Kaggle WSDM - KKBox's Churn Prediction (v1) | `train`(정답) · `transactions`(결제) · `user_logs`(청취) · `members_v3`(회원) |
| **기준일 (누수 차단)** | `2017-01-31` 이전 기록만 집계 | 가입 기간은 `2017-02-01` 기준, 정답 라벨이 판정되는 2월 이후 결제 혼입 차단 |
| **표본 · 분할** | **100,000명** 층화 추출 → **7 : 3** 분할 | 1차 15만 명 추출 → 회원 정보 미등록 결측(~9%) 제거 → 최종 10만 명 재추출(이탈률 6.60% 유지) → Train 7만 / Test 3만 (`StratifiedKFold` 5-fold 병행) |
| **보관 · 연동** | [Google Drive (data/)](https://drive.google.com/drive/folders/1pX51XgOQD7hLYjhG-cV_QiME3BoKvG5Z?usp=drive_link) | 용량·약관 정책상 Git 제외, 링크 다운로드 또는 common/data.py 자동 로드 |

### 3-2. EDA 핵심 발견
* **핵심 이탈 판별 신호:** 자동 갱신 여부(`last_ok_renew`), 요금제 기간(`last_plan_days`), 누적 결제 이력(`tx_cnt`) 등 계약·결제 지표
* **청취 행동 지표 특성:** 단일 변수 기준 변별력은 결제 지표 대비 낮으나, 최근 청취 추세 및 결제 조건과 결합 시 보조적 설명력 확보

<details>
<summary><b>EDA 주요 변수별 수치 및 처리 기준 보기 (100,000명 표본 기준)</b></summary>
<br>

| 발견 항목 | 주요 수치 (최신 `train_set.csv` 기준) | 후속 처리 |
|---|---|---|
| **클래스 불균형** | 유지 93,403명(93.40%) : 이탈 6,597명(6.60%) | PR-AUC · LogLoss 평가, 층화 분할 및 원본 확률 보정 유지 |
| **품질 불량 컬럼** | `gender` 결측 ~65% · `bd`(나이) 비현실 이상치 다수(`[-7168, 2016]`) | 왜곡 방지를 위해 모델 변수에서 제외 |
| **자동 갱신 상태** | 자동 갱신 유지 `0.32%` vs 미유지 `41.48%` (단독 AUC 강도 `0.9320`) | `last_ok_renew` 핵심 변수 반영 |
| **요금제 기간** | 월정액(8~30일) `5.17%` vs 7일 이하 `82.69%` · 90일 초과 `54.57%` | `last_plan_days` 파생 |
| **결제 이력** | 이탈자 누적 결제 수 중앙값 `9건` vs 유지자 `17건` | `tx_cnt` 파생 |
| **청취 공백** | 마지막 청취 후 0일 `2.99%` → 8~30일 `23.59%` → 30일 초과 `11.87%` | `days_since_last_log` 파생 |

</details>

### 3-3. 전처리 · 변수 요약 (총 22개: 기존 2개 + 파생 20개)
최종 데이터 결측 `0셀`. 기간 내 행동 기록 부재는 `0`으로 집계(행동 없음 정보 유지)하고, 하루 청취 시간(`total_secs`)은 물리적 유효 범위인 `0 ~ 86,400`초로 클리핑 정제함.

| 그룹 | 개수 | 핵심 내용 | 대표 변수 |
|---|:---:|---|---|
| **결제 (파생 6)** | 6 | 자동 갱신 상태 · 누적 결제 이력 · 일 단가 · 할인 여부 | `last_ok_renew` · `tx_cnt` · `cancel_ratio` · `daily_plan_price` · `last_plan_days` · `is_discounted` |
| **청취량 (파생 9)** | 9 | 최근 7·14·30일 청취 합계 · 일평균 · 증감 추세 | `secs_7d_sum` · `secs_14d_sum` · `secs_30d_sum` · `secs_trend_14d` · `total_day` · `monthly_total_sec_mean` |
| **청취 습관 (파생 4)** | 4 | 청취 공백 · 곡 다양성 · 완청/스킵 비율 | `days_since_last_log` · `unique_mean` · `ration_almost` · `ratio_25` |
| **회원 (기존 2 + 파생 1)** | 3 | 가입 경과일(파생) · 거주 지역 · 가입 경로 | `tenure_days` · `city` · `registered_via` |

---

## 4. 모델링 · 평가

> 📄 **상세 학습·튜닝 및 평가·SHAP 분석 과정:** [인공지능 학습 결과서 (Notion)](https://app.notion.com/p/KKBox-69e2147b11e4823c9668017a25cd03a5?source=copy_link)

### 4-1. 모델 비교 및 최종 선정
* **검증 조건:** 동일 분할(Train 7만) · 5-fold 층화 CV · Optuna 30회 튜닝

| 모델 | OOF Log Loss ↓ | OOF PR-AUC ↑ (±표준편차) | Precision (Recall 0.75) | Test PR-AUC | 학습 시간 | 판정 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **CatBoost** | **0.1550** | **0.536 (±0.021)** | 0.344 | 0.529 | 41초 | ✅ **최종 선정** |
| **XGBoost** | 0.1573 | 0.534 (±0.022) | 0.345 | 0.530 | 2초 | 동률 |
| **LightGBM** | 0.1612 | 0.531 (±0.023) | 0.345 | 0.529 | 3초 | 동률 (확률 과대추정) |
| **랜덤 포레스트** | 0.1562 | 0.530 (±0.024) | 0.340 | 0.528 | 58초 | 동률 |
| **로지스틱 회귀** | 0.1638 | 0.488 (±0.023) | 0.327 | 0.486 | 14초 | 탈락 (기준 모델) |

<details>
<summary><b>모델링 설계 및 선정 세부 기준 보기</b></summary>
<br>

* **평가 원칙:** Test 3만 명은 최종 선정된 1개 모델 평가에만 사용
* **범주형 처리:** `city` · `registered_via` — 로지스틱 회귀(원-핫 인코딩) / CatBoost(자체 범주형 지정)
* **불균형 처리:** 샘플링·가중치 보정 시 예측 확률이 부풀려져 Log Loss·순이익 계산이 왜곡되므로 원본 분포(6.6%) 유지 후 임계값 조정 [9, 10]
* **선정 규칙:** OOF PR-AUC 1위와 차이가 fold 표준편차 이내면 `Log Loss` 최저 모델 선택 (앙상블은 `+0.0014`로 기준 `+0.01` 미달)

</details>

### 4-2. 임계값 선정 · 위험 등급 운영안
> **최종 Test 성능 (임계값 `0.10` · OOF Recall 0.75 기준)**  
> `Recall 0.765` · `Precision 0.340` · `Top-decile Lift 6.5` (상위 10% 접촉 시 전체 이탈자 65% 포착) · `Kaggle Private Log Loss 0.110`

| 위험 등급 | 예측 확률 기준 | 회원 비중 | 실제 이탈률 | 이탈자 포착 비중 | 권장 리텐션 대응 |
|---|:---:|:---:|:---:|:---:|---|
| 🔴 **고위험** | `0.32` 이상 | 6.4% | **52.5%** | 50.6% | 할인 쿠폰 등 고관여 혜택 (인당 `NT$57`까지 순이익 확보) |
| 🟡 **중위험** | `0.10` ~ `0.32` | 8.5% | **20.1%** | 25.8% | 개인화 플레이리스트 안내 · 복귀 유도 메시지 |
| 🟢 **저위험** | `0.10` 미만 | 85.2% | **1.8%** | 23.5% | 프로모션 미발송 (마케팅 비용 절감) |

* **SHAP 핵심 기여 변수 :** `last_ok_renew`(자동 갱신) > `secs_30d_sum`(30일 청취량) > `tx_cnt`(결제 횟수) > `daily_plan_price`(일 단가) > `registered_via`(가입 경로)

---

## 5. 시스템 화면

> - **실시간 대시보드**: [https://staytune.streamlit.app](https://staytune.streamlit.app)
> - **페이지별 상세 설명**: [Notion 안내 페이지](https://app.notion.com/p/Stay-Tune-UI-UX-d572147b11e483c6ae5d810064db0125?source=copy_link)

<details>
<summary><b>01 이탈 현황</b> — 전체 이탈률 · 위험 등급별 규모 · 주요 이탈 신호</summary>
<br>
<img src="docs/screenshots/01_overview.png" width="100%">
</details>

<details>
<summary><b>02 원인 · 패턴 분석</b> — 결제 · 청취 패턴별 실제 이탈률 및 영향 변수</summary>
<br>
<img src="docs/screenshots/02_patterns.png" width="100%">
</details>

<details>
<summary><b>03 위험 회원 관리</b> — 위험 회원 목록 · 개별 SHAP 원인 · What-if 시뮬레이션</summary>
<br>
<img src="docs/screenshots/03_1_risk_list.png" width="100%">
<br><br>
<img src="docs/screenshots/03_2_diagnose.png" width="100%">
</details>

<details>
<summary><b>04 리텐션 전략 · 캠페인</b> — 원인별 대응 메시지 생성 · 예산별 예상 순이익</summary>
<br>
<img src="docs/screenshots/04_1_action.png" width="100%">
<br><br>
<img src="docs/screenshots/04_2_campaign.png" width="100%">
</details>

<details>
<summary><b>05 모델 관리</b> — 모델 성능 비교 · 최종 모델 평가 · 선정 근거</summary>
<br>
<img src="docs/screenshots/05_models.png" width="100%">
</details>

---

## 6. 실행 방법

배포된 웹 대시보드는 별도 설치 없이 [https://staytune.streamlit.app](https://staytune.streamlit.app)에서 바로 이용할 수 있습니다.

<details>
<summary><b>로컬 환경 실행 및 모델 학습 가이드</b></summary>
<br>

1. **저장소 클론 및 패키지 설치**
   ```bash
   git clone https://github.com/yejun-kim-dev/SKN38-2nd-2Team.git
   cd SKN38-2nd-2Team
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **데이터 준비 (택 1)**
   - [Google Drive](https://drive.google.com/drive/folders/1pX51XgOQD7hLYjhG-cV_QiME3BoKvG5Z?usp=drive_link)에서 전처리 데이터(`train_set.csv`)를 다운로드해 로컬 `data/` 폴더에 저장
   - 또는 환경 변수 · `.streamlit/secrets.toml`에 `DATA_URL` 설정 시 앱 실행 중 자동 다운로드 (`common/data.py`)

3. **대시보드 실행**
   ```bash
   python -m streamlit run app/app.py
   ```

4. **모델 학습 및 평가 (선택)**
   ```bash
   python models/cat.py                  # 개별 모델 학습 (logreg | rf | xgb | lgbm | cat)
   python analysis/compare.py            # 5종 모델 성능 비교
   python analysis/final.py --model cat  # 최종 모델 선정 및 SHAP 산출
   ```

</details>

---

## 7. 한계 및 개선 방향

* **비자발적 이탈 포착:** 놓친 이탈자의 98%가 자동 갱신 유지 회원 → **카드 만료·결제 실패 등 결제 시스템 로그 연동**
* **결제 시계열 변수 보강:** 청취 파생변수(`secs_trend_14d`, `days_since_last_log` 등) 고도화에도 청취 변수 단독 AUC `0.51~0.55` 한계 → **과거 해지·재가입 이력 등 결제 시계열 변수 추가**
* **학습 표본 확장:** 전체 99만 명 중 10만 명 샘플 기반 학습 → **전체 회원 데이터로 스케일업하여 일반화 성능 강화**
* **시계열 순서 반영:** 구간별 집계(7·14·30일 요약치) 중심 피처 구성 → **일별 행동 순서를 직접 학습하는 시계열 모델 검토**
* **캠페인 효과 검증:** 모델 예측만으로는 쿠폰 지급 후 실제 잔존 여부 확인 불가 → **실서비스 적용 시 A/B 테스트 수행**

---

## 8. 팀 소개

| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<img src="https://github.com/yejun-kim-dev.png" width="100" height="100">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<img src="https://github.com/g3gogogo.png" width="100" height="100">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<img src="https://github.com/aristotle1160.png" width="100" height="100">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<img src="https://github.com/github.png" width="100" height="100">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<img src="https://github.com/airnsie-sudo.png" width="100" height="100">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; |
|:---:|:---:|:---:|:---:|:---:|
| **김예준** | **노지훈** | **이승화** | **이현지** | **한기현** |
| [@yejun-kim-dev](https://github.com/yejun-kim-dev) | [@g3gogogo](https://github.com/g3gogogo) | [@aristotle1160](https://github.com/aristotle1160) | [@ira1234847](https://github.com/ira1234847) | [@airnsie-sudo](https://github.com/airnsie-sudo) |
| **PM · 모델 · 앱** | **데이터 · 모델링** | **서비스 · 전략** | **전처리 보조 · 문서** | **모델 · 결과서** |
| PM · 파이프라인 설계<br>XGB·RF 구축 및 모델 비교<br>하이퍼파라미터 튜닝·선정<br>SHAP 분석·Streamlit 배포 | 데이터 전처리·층화 추출<br>EDA · 파생변수 설계<br>LGBM·CatBoost 튜닝<br>최종 발표 | 리텐션 전략 수립<br>대시보드 기획·연동<br>발표 자료 구성<br>  | 데이터 전처리 보조<br>데이터 전처리 결과서<br>발표 자료(PPT) 제작<br>  | 로지스틱 회귀 구축<br>임계값별 성능 분석<br>인공지능 학습 결과서<br>  |

---

## 9. 참고 문헌

<details>
<summary><b>본문 인용 문헌 목록 보기 (10편)</b></summary>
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
