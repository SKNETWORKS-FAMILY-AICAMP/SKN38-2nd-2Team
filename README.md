<div align="left">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo_dark.png">
  <img src="docs/images/logo_light.png" alt="StayTune - 구독형 음악 서비스 고객 이탈 예측 분석 시스템" width="250">
</picture>

**구독 만료를 앞둔 회원 중 다음 달 떠날 회원을 미리 찾고, 이유와 대응까지 한 화면에서 제시하는 리텐션 의사결정 시스템**

[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?logo=streamlit&logoColor=white)](https://staytune.streamlit.app)
[![Preprocessing Report](https://img.shields.io/badge/Docs-%EB%8D%B0%EC%9D%B4%ED%84%B0_%EC%A0%84%EC%B2%98%EB%A6%AC_%EA%B2%B0%EA%B3%BC%EC%84%9C-2EA44F?logo=notion&logoColor=white)](여기에_전처리_결과서_노션_링크)
[![Training Report](https://img.shields.io/badge/Docs-%EC%9D%B8%EA%B3%B5%EC%A7%80%EB%8A%A5_%ED%95%99%EC%8A%B5_%EA%B2%B0%EA%B3%BC%EC%84%9C-0969DA?logo=notion&logoColor=white)](여기에_학습_결과서_노션_링크)
![Python](https://img.shields.io/badge/Python-3.10~3.12-3776AB?logo=python&logoColor=white)
[![Kaggle](https://img.shields.io/badge/Kaggle-KKBox_Churn-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge)

| 분석 회원 | 변수 | 이탈률 | 최종 모델 | 성능 (test) | 상위 10% 연락 시 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 100,000명 | 22개 | 6.6% | CatBoost | Recall 0.76 · Precision 0.34 · PR-AUC 0.53 | 이탈자 65% 포착 (무작위 대비 6.5배) |

---

## 1. 프로젝트 개요

### 배경 및 이탈 정의
구독형 음악 스트리밍 서비스 **KKBox**가 공개한 실제 구독 데이터(회원 99만 명 · 결제 2,100만 건 · 청취 로그 4억 행, 약 30GB)를 기반으로, 대용량 처리 및 층화 표본(100,000명) 설계를 거쳐 다음 달 이탈 회원을 사전에 예측합니다.

* **이탈 정의 (`WSDMChurnLabeller.scala` 기준):** 구독 만료 후 30일 이내에 유효한 갱신 결제가 없는 경우(단순 미접속·해지 신청과 구분)
  * `is_churn = 1` (이탈): 2017년 2월 만료 후 30일 내 미갱신 — **6,597명 (6.6%)**
  * `is_churn = 0` (유지): 30일 내 재구독 완료 — **93,403명 (93.4%)**

### 목표 · KPI
이탈자를 최대한 포착하되, 모델이 무작위 추출보다 유의미하게 높은 효율을 내는 구간까지만 리텐션 비용을 집행합니다.

| 구분 | 핵심 지표 | 목표 기준 | 선정 근거 |
|---|---|---|---|
| **모델 탐지** | Recall / Precision | Recall ≥ 0.75에서 Precision 최대화 | 이탈자 매출 손실 방어 및 쿠폰 낭비 최소화 |
| **모델 선정** | PR-AUC | 비교 모델 중 최고치 | 6.6% 극심한 불균형 데이터 평가에 적합 |
| **비즈니스** | Top-decile Lift / 예상 순이익 | 상위 10% 포착 배수 극대화 / 순이익 > 0 | 캠페인 비용 대비 실질 방어 매출 검증 |

### 핵심 기능 요약

| 1. 위험 탐지 | 2. 원인 · 시나리오 진단 | 3. 리텐션 실행 |
|:---|:---|:---|
| 회원별 이탈 확률 예측 및<br>**고 · 중 · 저위험** 등급 분류 | **SHAP** 이탈 요인 Top 3 분석 및<br>청취·요금제 **What-if** 시뮬레이션 | **Claude API** 맞춤 대응 메시지 생성 및<br>캠페인 예산 · 예상 순이익 산출 |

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
├── archive/             # 기준일 수정 전(누수 수정 전) 실험 결과 아카이브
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

### 3-1. 출처 · 표본
**원본 4개 테이블을 회원 1명 = 1줄로 요약하고, 10만 명을 층화 추출함.**

- **출처**: Kaggle [WSDM - KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge) — 정답(`train`) · 결제(`transactions`) · 청취(`user_logs`) · 회원(`members_v3`)
- **기준일**: 2017-01-31까지의 결제 · 청취 기록만 사용 (가입 기간은 2017-02-01 기준). 정답을 만드는 2월 결제가 변수에 섞이지 않게 차단
- **표본 · 분할**: 회원 정보가 있는 회원 중 10만 명 층화 추출 (이탈률 6.6% 유지) → train 7만 / test 3만 (7:3 층화)
- **보관 · 연동**: Kaggle 약관 및 용량 정책에 따라 팀 공유 Google Drive(`data/` 폴더)로 관리 (git 제외 · `common/data.py`에서 미존재 시 자동 다운로드)

### 3-2. EDA 핵심 발견
**갱신 상태 · 결제 이력이 가장 강한 이탈 신호이고, 청취 변수는 단독으로는 약함.** *(상세: [reports/1_eda.ipynb](reports/1_eda.ipynb))*

| 발견 | 수치 | 이후 처리 |
|---|---|---|
| 클래스 불균형 | 이탈 6.6% : 유지 93.4% | PR-AUC로 평가 · 층화 분할 |
| 품질 불량 컬럼 | `gender` 결측 65% · `bd`(나이) 이상값 67% | 변수에서 제외 |
| 청취 공백이 길수록 이탈 소폭 증가 | 마지막 청취 후 0일 6.0% → 31일 이상 8.0% | `days_since_last_log` |
| 요금제 기간별 이탈 차이 | 월정액(8 ~ 30일) 5.2% vs 7일 이하 54.2% · 31일 이상 47.2% | `last_plan_days` |
| 가입 경로별 이탈 차이 | 경로 7: 3.1% vs 경로 4: 17.4% | `registered_via` |
| 자동 갱신 상태 | 자동 갱신 유지 2.0% vs 아님 34.6% (단독 AUC 0.82) | `last_ok_renew` |
| 결제 이력 | 이탈자 결제 수 중앙값 9건 vs 유지자 17건 | `tx_cnt` |

### 3-3. 전처리 · 변수 요약 (22개)
**최종 데이터 결측 0개.** 행동 기록 미존재는 0으로 채움(행동 없음 정보 유지) [6], 하루 청취 시간은 `0 ~ 86,400초` 범위로 정제. *(상세 산출식은 데이터 전처리 결과서 참조)*

| 그룹 | 개수 | 핵심 내용 | 대표 변수 |
|---|:---:|---|---|
| 결제 | 6 | 갱신 상태 · 결제 이력 · 가격 | `last_ok_renew` · `tx_cnt` · `cancel_ratio` · `daily_plan_price` · `last_plan_days` · `is_discounted` |
| 청취량 | 9 | 최근 청취 합계 · 일평균 · 증감 추세 | `secs_7d_sum` · `secs_14d_sum` · `secs_30d_sum` · `secs_trend_14d` · `total_day` |
| 청취 습관 | 4 | 공백 · 다양성 · 완청 비율 | `days_since_last_log` · `unique_mean` · `ration_almost` · `ratio_25` |
| 회원 | 3 | 가입 기간 · 거주 지역 · 가입 경로 | `tenure_days` · `city` · `registered_via` |

---

## 4. 모델링 · 평가

### 4-1. 모델 · 검증 방법
**5개 모델을 동일 분할 · 5-fold 층화 CV(OOF) · Optuna 30회 튜닝으로 비교** (`common/`). test 3만 명은 최종 선정된 1개 모델 평가에만 사용.

- **비교 모델**: 로지스틱 회귀(기준) · 랜덤 포레스트 · XGBoost · LightGBM · CatBoost
- **범주 처리**: `city` · `registered_via`는 로지스틱 회귀에서 원-핫 인코딩, CatBoost에서 범주형 변수로 지정

### 4-2. 결과 비교
**CatBoost(튜닝) 최종 선정.** 부스팅 3종 · 랜덤 포레스트는 PR-AUC 차이가 fold 편차 이내로 동률이며, Log Loss가 가장 낮은 CatBoost를 채택함.

| 모델 | Log Loss ↓ | PR-AUC ↑ (±fold 표준편차) | Precision (Recall 0.75) | test PR-AUC | 학습 시간 | 판정 |
|---|---|---|---|---|---|---|
| **CatBoost** | **0.1550** | **0.536** (±0.021) | 0.344 | 0.529 | 41초 | **최종** |
| XGBoost | 0.1573 | 0.534 (±0.022) | 0.345 | **0.530** | **2초** | 동률 |
| LightGBM | 0.1612 | 0.531 (±0.023) | **0.345** | 0.529 | 3초 | 동률 (확률 부풀려짐) |
| 랜덤 포레스트 | 0.1562 | 0.530 (±0.024) | 0.340 | 0.528 | 58초 | 동률 |
| 로지스틱 회귀 | 0.1638 | 0.488 (±0.023) | 0.327 | 0.486 | 14초 | 탈락 (기준 모델) |

<details>
<summary><b>선정 규칙 · 튜닝 전후 · 불균형 처리 비교</b></summary>

<br>

- **선정 규칙**: OOF PR-AUC 1위와 차이가 fold 표준편차 이내면 동률 → Log Loss가 가장 낮은 모델 선택 (앙상블은 +0.0014로 기준 +0.01 미달하여 미채택)
- **불균형 처리**: 언더·오버샘플링 및 클래스 가중치는 PR-AUC 개선 없이 예측 확률만 부풀려 Log Loss와 순이익 계산을 왜곡하므로 원본 분포 유지 후 임계값 조정 채택 [9, 10]
- 전체 자동 비교 리포트: [results/train_set/SUMMARY.md](results/train_set/SUMMARY.md)

</details>

### 4-3. 임계값 선정 · 위험 등급
**임계값 0.10 (OOF Recall 0.75 지점).** 이보다 낮추면 추가 연락 대상의 실제 이탈률이 전체 평균(6.6%) 이하로 떨어져 모델 활용 실익이 사라짐.

| 위험 등급 | 기준 (이탈 확률) | 회원 비율 | 실제 이탈률 | 전체 이탈자 중 | 대응 |
|---|---|---|---|---|---|
| 고위험 | 0.32 이상 (Recall 0.5 지점) | 6.4% | 52.5% | 50.6% | 쿠폰 등 비용 큰 대응 (NT$57까지 이익) |
| 중위험 | 0.10 이상 (최종 임계값) | 8.5% | 20.1% | 25.8% | 안내 · 추천 메시지 |
| 저위험 | 0.10 미만 | 85.2% | 1.8% | 23.5% | 대응 없음 |

- **최종 test 성능**: Recall 0.765 · Precision 0.340 · Top-decile lift 6.5 (상위 10% 연락 시 이탈자 65% 포착) [3] *(등급별 비율은 반올림으로 합계가 100%와 ±0.1%p 차이날 수 있음)*
- **SHAP 주요 변수** [5]: `last_ok_renew`(자동 갱신 유지 여부) > `secs_30d_sum`(최근 30일 청취량) > `tx_cnt`(누적 결제 수) > `daily_plan_price`(일일 요금 단가) > `registered_via`(가입 경로)

### 4-4. 기준일 설정 · 데이터 누수 점검
**변수 기준일을 공식 라벨 코드와 동일한 2017-01-31로 고정함.** 초기 2/28 기준 설정 시 2월 갱신 결제(= 정답)가 변수에 혼입되는 누수를 발견해 수정함 [8]. *(점검 과정: [reports/2_leak_check.ipynb](reports/2_leak_check.ipynb))*

| 점검 | 기준일 2/28 (수정 전) | 기준일 1/31 (수정 후) |
|---|---|---|
| `last_ok_renew` 단독 AUC | 0.933 | 0.822 |
| 최종 모델 OOF PR-AUC | 0.838 | 0.536 |
| Kaggle Log Loss (Private) | 0.124 | **0.110** |

---

## 5. 시스템 화면

- **실시간 대시보드**: [https://staytune.streamlit.app](https://staytune.streamlit.app)
- **페이지별 상세 설명**: [Notion 안내 페이지](https://app.notion.com/p/Stay-Tune-UI-UX-d572147b11e483c6ae5d810064db0125?source=copy_link)

<details open>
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
   git clone [https://github.com/yejun-kim-dev/SKN38-2nd-2Team.git](https://github.com/yejun-kim-dev/SKN38-2nd-2Team.git)
   cd SKN38-2nd-2Team
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **데이터 준비 (택 1)**
   - 팀 공유 Google Drive `data/` 폴더의 `train_set.csv`를 로컬 `data/` 폴더에 저장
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

## 7. 한계 · 개선 방향

- **표본**: 전체 99만 명 중 10만 명만 사용 → 전체 회원으로 확장 학습
- **놓친 이탈자**: 놓친 이탈자의 98%가 자동 갱신 유지 회원 → 카드 만료 · 결제 실패 등 추가 로그 연동 필요
- **청취 변수 한계**: 기준일 수정 후 청취 변수 단독 AUC 0.51 ~ 0.55 → 과거 이탈 이력 등 결제 시계열 변수 보강
- **캠페인 효과 검증**: 쿠폰 지급 후 실제 잔존 여부는 모델로 알 수 없음 → 실서비스 적용 시 A/B 테스트 필요
- **시계열 순서 반영**: 30일 청취를 합계 · 평균으로 집계 → 일별 순서를 반영하는 시계열 모델 검토 [7]

---

## 8. 팀 소개

| <img src="https://github.com/yejun-kim-dev.png" width="90"> | <img src="https://github.com/g3gogogo.png" width="90"> | <img src="https://github.com/aristotle1160.png" width="90"> | <img src="https://github.com/github.png" width="90"> | <img src="https://github.com/airnsie-sudo.png" width="90"> |
|:---:|:---:|:---:|:---:|:---:|
| **김예준** | **노지훈** | **이승화** | **이현지** | **한기현** |
| [@yejun-kim-dev](https://github.com/yejun-kim-dev) | [@g3gogogo](https://github.com/g3gogogo) | [@aristotle1160](https://github.com/aristotle1160) | GitHub 등록 예정 | [@airnsie-sudo](https://github.com/airnsie-sudo) |
| **PM · 모델 · 앱** | **데이터 · 모델링** | **서비스 · 전략** | **전처리 보조 · 문서** | **모델 · 결과서** |
| PM · 파이프라인 설계<br>XGB·RF 모델·비교<br>이탈 요인 분석(SHAP)<br>Streamlit 개발·배포 | 데이터 전처리·층화 추출<br>EDA · 파생변수 설계<br>LGBM·CatBoost 튜닝<br>최종 발표 | 리텐션 전략 수립<br>대시보드 기획·연동<br>발표 자료 구성<br>  | 데이터 전처리 보조<br>데이터 전처리 결과서<br>발표 자료(PPT) 제작<br>  | 로지스틱 회귀 구축<br>임계값별 성능 분석<br>인공지능 학습 결과서<br>  |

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
