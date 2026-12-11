# 1. 인공지능 데이터 전처리 결과서

**목적:** KKBOX 원본 데이터를 분석하고, 고객 이탈 예측 모델에 쓸 수 있게 가공한 과정을 근거와 함께 기록한다.
**전체 흐름:** 데이터 출처·문제 정의 → EDA·품질 확인 → 주요 변수 분석 → 전처리·피처 생성 → 데이터 분리·최종 산출물
**담당:** 데이터·EDA 담당자 / 최종 취합: 통합 담당자

> **출처:** 그림 · 표 · 수치는 [reports/1_eda.ipynb](../reports/1_eda.ipynb)(→ `results/train_set/0_eda/`)와 `analysis/check_data.py` 실행 결과
> 🔎 = 코드로 확인되지 않은 추정

## 요약

| 항목 | 내용 |
|---|---|
| 원본 | Kaggle *WSDM - KKBox's Churn Prediction Challenge* (v1: train · transactions · user_logs, 공통: members_v3) |
| 예측 대상 | 2017년 2월 구독 만료 회원의 이탈 여부 (`is_churn`, 이탈 = 1) |
| 최종 데이터 | `data/train_set.csv` · **10만 명 × 22개 변수** · 이탈률 **6.60%** (유지:이탈 = 14.2:1) |
| 변수 기준일 | 2017-01-31까지의 기록만 집계 (가입 기간은 2017-02-01 기준) = Kaggle 공식 라벨 코드의 historyCutoff |
| 분할 | train 70,000 / test 30,000 · 층화 7:3 · 이탈률 6.597% / 6.597% |
| 결측 | 최종 데이터 NaN 0개 (집계 기록이 없으면 0으로 채움) |
| 누수 수정 | 기준일 2/28 → 1/31. 2월 갱신 결제(= 정답)가 변수에 섞이던 문제 해결 · `last_ok_renew` 단독 AUC 0.93 → 0.82 (1-6 참고) |

---

## 1-1. 프로젝트 및 데이터 개요

<details>
<summary><b>체크리스트</b> (10/10)</summary>

- [x] 프로젝트 배경 및 비즈니스 필요성 파악
- [x] 고객 이탈 예측 프로젝트의 목적 작성
- [x] 데이터 수집 출처 확인
- [x] 데이터셋의 수집 기간 및 관측 범위 확인
- [x] 실제 사용한 원본 데이터 파일 목록 정리
- [x] 각 데이터 파일의 역할 파악
- [x] 각 데이터 파일의 주요 컬럼 및 의미 확인
- [x] 데이터 파일별 행·열 크기 확인
- [x] 데이터 간 연결 기준 및 공통 키 확인
- [x] 프로젝트에서 사용할 데이터 범위 정리

</details>

<details>
<summary><b>배경 · 목적</b></summary>

<br>

- **배경:** KKBOX는 대만의 음악 스트리밍 구독 서비스로, 매출 대부분이 월 단위 구독 갱신에서 나온다. 신규 회원 유치보다 기존 회원 유지 비용이 낮기 때문에, 떠날 회원을 미리 찾아 리텐션 조치(쿠폰·안내)를 하는 것이 매출 방어의 핵심이다.
- **목적:** 회원의 결제·청취·가입 정보로 **구독 만료 후 재구독하지 않을(이탈) 회원을 미리 예측**하고, 위험 회원 목록과 이탈 요인을 Streamlit 앱으로 제공한다.

</details>

<details>
<summary><b>원본 파일 · 크기 · 역할</b></summary>

<br>

출처: Kaggle *WSDM - KKBox's Churn Prediction Challenge* (2017, KKBOX 제공). 공통 키는 모두 **`msno`(회원 ID)**

| 데이터 | 실제 파일 | 행 × 열 | 회원 수 | 기간 | 주요 컬럼 | 활용 목적 |
|---|---|---|---|---|---|---|
| Train | `train.csv` (v1) | 992,931 × 2 | 992,931 | 2017-02 만료자 | `msno`, `is_churn` | 지도학습 타깃 (이탈률 6.39%) |
| Members | `members_v3.csv` | 6,769,473 × 6 | 6,769,473 | 가입일 2004-03 ~ 2017-04 | `city`, `bd`(나이), `gender`, `registered_via`, `registration_init_time` | 회원 특성 |
| Transactions | `transactions.csv` (v1) | 21,547,746 × 9 | 2,363,626 | 2015-01-01 ~ 2017-02-28 | `payment_plan_days`, `plan_list_price`, `actual_amount_paid`, `is_auto_renew`, `transaction_date`, `membership_expire_date`, `is_cancel` | 결제·갱신 패턴 |
| User Logs | `user_logs.csv` (v1) | 392,106,543 × 9 | — | 2015-01-01 ~ 2017-02-28 | `date`, `num_25/50/75/985/100`(곡을 25%·50%… 들은 횟수), `num_unq`(고유 곡 수), `total_secs` | 청취 행동 |

**사용하지 않은 파일과 이유**

| 파일 | 이유 |
|---|---|
| `train_v2.csv` · `transactions_v2.csv` · `user_logs_v2.csv` | 2017-03 만료자 기준 대회 갱신본. v1과 라벨 기준월이 달라 섞으면 기간이 어긋남 → 학습은 v1로 통일. (Kaggle 제출용 변수 생성에만 v2 사용: `analysis/kaggle_submit.py`) |
| `sample_submission_*.csv` | 대회 제출 양식 (약 90.7만 명) |

</details>

<details>
<summary><b>사용 범위 · 연결 방식</b></summary>

<br>

```
train.csv (msno, is_churn) ─┬─ transactions  → 회원별 결제 집계 6개
   층화 표본 추출           ├─ members_v3    → 회원 정보 3개
                            └─ user_logs     → 청취 집계 13개
                               (모두 msno 기준 left join, 기준일 2017-01-31)
```

- 코드: `data/Sampling.py`(층화 추출) → `data/data_load.py`의 `build_feature_dataset()`
- **표본 10만 명**: 원본 99만 명 · 로그 3.9억 행을 팀 노트북 환경에서 반복 실험하기 어려워 이탈 비율을 유지하는 층화 추출로 축소
- **members_v3에 없는 회원 제외 (추정 🔎)**: train 회원 중 115,770명(11.7%)은 members_v3에 없어 가입 기간·도시를 만들 수 없음. 이 회원들을 뺀 집단의 이탈률(6.57%)이 최종 데이터 이탈률(6.60%)과 일치 → 결측 회원 제외 후 추출한 것으로 보임 (원본 전체 6.39%와 다름)

</details>

---

## 1-2. 비즈니스 문제 정의 및 타깃 설정

<details>
<summary><b>체크리스트</b> (13/13)</summary>

- [x] 고객 이탈 예측의 필요성 정리
- [x] KKBOX 데이터에서 사용하는 이탈 정의 확인
- [x] 이탈 고객과 유지 고객의 구분 기준 확인
- [x] 이탈 고객(1)의 의미 확인
- [x] 유지 고객(0)의 의미 확인
- [x] 타깃 변수(`is_churn`)의 제공 방식 확인
- [x] 타깃 라벨의 생성 기준 확인
- [x] 예측 대상이 되는 회원의 범위 확인
- [x] 모델이 예측하는 시점과 실제 이탈 판정 시점 구분
- [x] 예측 결과를 활용할 비즈니스 목적 작성
- [x] 해지 요청(`is_cancel`)과 실제 이탈 라벨의 차이 확인
- [x] 자동 갱신 여부와 실제 이탈 여부의 차이 확인
- [x] 결제 기록이 없는 회원의 데이터 해석 기준 확인

</details>

<details>
<summary><b>이탈 정의 · 타깃</b></summary>

<br>

> 이탈은 단순 미접속이나 해지 요청이 아니라, **구독 만료 후 30일 이내에 유효한 새 결제(갱신)가 없는 상태**로 정의한다. (Kaggle 대회 정의, 라벨 생성 코드 `WSDMChurnLabeller.scala` 제공)

| 값 | 의미 | 최종 데이터 |
|---|---|---|
| `is_churn = 1` | 2017년 2월에 구독이 만료됐고, 만료 후 30일 안에 재구독하지 않음 | 6,597명 (6.60%) |
| `is_churn = 0` | 만료 후 30일 안에 재구독(갱신) | 93,403명 (93.40%) |

- **제공 방식:** 대회가 `train.csv`로 회원별 0/1 라벨을 직접 제공 (팀이 만든 라벨 아님)
- **예측 대상:** 2017년 2월에 구독 만료 예정인 회원 (train.csv에 있는 회원만)
- **시점 구분**

| 구분 | 시점 |
|---|---|
| 예측 시점 (변수 기준일) | 2017-01-31 (이날까지의 결제·청취 기록만 사용, 공식 라벨 코드 historyCutoff) |
| 이탈 판정 | 2월 만료일 + 30일 (늦으면 2017-03 말) → 예측 시점과 판정 기간이 겹치지 않음 |

- **활용 목적:** 이탈 확률이 높은 회원을 골라 리텐션 캠페인 대상 선정 → 앱 `위험 회원` · `캠페인` 화면

</details>

<details>
<summary><b>헷갈리는 개념 3가지</b></summary>

<br>

| 개념 | 차이 | 데이터 근거 |
|---|---|---|
| 해지 요청 `is_cancel` ≠ 이탈 | 해지 요청은 "자동 갱신을 끄겠다"는 의사 표시일 뿐, 이후 수동으로 다시 결제할 수 있음. 이탈은 **실제 결제가 없었는지**로 판정 | 원본 결제 중 `is_cancel=1`은 4.0% · 해지 비율 `cancel_ratio`가 0인 회원이 77.9%인데도 이탈자는 존재 |
| 자동 갱신 `is_auto_renew` ≠ 유지 | 자동 갱신이 켜져 있어도 결제 실패·해지로 떠날 수 있고, 꺼져 있어도 수동 결제로 남을 수 있음 | 마지막 결제가 "자동 갱신 O · 해지 X"(`last_ok_renew=1`)인 회원 이탈률 2.0%, 아니면 34.6% → 강하게 관련되지만 같은 것은 아님 (자동 갱신 회원 이탈자 = 전체 이탈자의 25%) |
| 결제 기록 없음 | 기준일(1/31) 이전 결제가 없는 회원 205명(0.2%, 2월 첫 결제 회원) → 결제 변수 0, 이탈률 27.3%. 청취 로그가 없는 회원도 있음 → 청취 변수 0 = "그 기간 청취 기록 없음" | `tx_cnt = 0` 0.2% · `secs_30d_sum = 0` 11.7% |

</details>

---

## 1-3. 데이터 탐색 및 품질 검토 (EDA)

<details>
<summary><b>체크리스트</b> (17/17 · 시각화 5/5)</summary>

- [x] 전체 데이터 크기 확인
- [x] 데이터별 행·열 구조 확인
- [x] 컬럼명 및 데이터 타입 확인
- [x] 데이터 타입이 적절한지 검토
- [x] 결측치 개수 확인
- [x] 결측치 비율 확인
- [x] 중복 데이터 개수 확인
- [x] 중복 데이터 발생 원인 확인
- [x] 수치형 변수의 기초 통계량 확인
- [x] 범주형 변수의 고유값 및 분포 확인
- [x] 변수별 분포 및 편향 확인
- [x] 이상치 및 극단값 확인
- [x] 주요 변수 간 상관관계 확인
- [x] 타깃 변수의 클래스 분포 확인
- [x] 이탈 고객과 유지 고객의 비율 확인
- [x] 클래스 불균형 여부 및 심각도 판단
- [x] 주요 EDA 결과와 데이터 품질 문제 정리

시각화: [x] 결측치 비율 · [x] 히스토그램 · [x] 이탈·유지 비율 · [x] 이탈 여부별 비교 · [x] 상관관계 히트맵

</details>

<details>
<summary><b>크기 · 타입</b></summary>

<br>

- 최종 데이터 100,000행 × 23열 (타깃 1 + 변수 22). 원본 파일 크기는 1-1 표 참고
- 타입: 실수 18개 · 정수 4개, 문자열 없음 (회원 ID `msno`는 인덱스)

| 검토 | 판단 |
|---|---|
| `city`, `registered_via` | 숫자로 저장됐지만 **코드값(범주)** → `common/config.py`의 `CAT_COLS`에 등록해 범주로 취급 (로지스틱은 원핫, CatBoost는 범주 지정, 나머지 트리는 그대로) |
| `last_ok_renew`, `is_discounted` | 0/1 이진 → 정수 그대로 적절 |
| 날짜 (`transaction_date` 등) | 원본은 `20170228` 같은 정수 → `pd.to_datetime(format="%Y%m%d")`로 변환 후 경과일 계산에만 쓰고 최종 데이터에는 남기지 않음 |

</details>

<details>
<summary><b>결측치</b></summary>

<br>

**그림 1** 변수별 0 비율

![변수별 0 비율](../results/train_set/0_eda/fig02_zero_ratio.png)

**원본 결측 (members_v3, 677만 명)**

![](../archive/sample_set_before_leak_fix/0_eda/raw_members_quality.png)

| 컬럼 | 결측·무효 비율 | 처리 |
|---|---|---|
| `gender` | NaN **65.4%** | 변수에서 제외 |
| `bd`(나이) | 0 이하 또는 100 초과 **67.2%** (최소 -7168, 최대 2016) | 변수에서 제외 |
| `city`, `registered_via`, `registration_init_time` | 0% | 사용 |

**최종 데이터:** NaN **0개**. 원본에 기록이 없으면 집계 단계에서 0으로 채웠기 때문(`data_load.py`의 `fillna(0)`) → **0 비율이 사실상 결측 신호**

| 0 비율 높은 변수 | 0 비율 | 0의 의미 | 진짜 결측인가 |
|---|---|---|---|
| `is_discounted` | 91.0% | 할인 결제 없음 | 아니오 (실제 값) |
| `cancel_ratio` | 77.9% | 해지 이력 없음 | 아니오 (실제 값) |
| `days_since_last_log` | 47.9% | 기준일 당일 청취 | 아니오 (실제 값) · 단, 로그가 아예 없어도 0 → 구분 안 됨 ⚠ |
| `secs_7d/14d/30d_*` | 21.1 / 15.5 / 11.7% | 기간 내 청취 없음 | 대부분 실제 0 (행동 신호) |
| `total_day` 등 전체 기간 로그 | 1.3% (1,306명) | 로그 기록 전혀 없음 | **정보 없음** |

</details>

<details>
<summary><b>중복</b></summary>

<br>

| 대상 | 중복 | 원인 · 처리 |
|---|---|---|
| members_v3 `msno` | 0 | — |
| transactions 완전 동일 행 | 3,339행 (0.02%) | 같은 날 같은 내용 결제가 두 번 기록된 것으로 보임. 비율이 매우 작고, `tx_cnt`에 1회 더해지는 정도라 유지 🔎 |
| 최종 데이터 `msno` | 0 | `build_feature_dataset()`에서 `drop_duplicates("msno")` · `common/data.py`에서 ID 유일성 검사 |
| 최종 데이터 변수값 완전 동일 행 | 238행 | 서로 다른 회원이 같은 값을 가진 것 (청취 없음 + 같은 플랜 등 단순한 회원). **다른 회원이므로 삭제하지 않음** |

</details>

<details>
<summary><b>기초 통계 · 분포 · 이상치</b></summary>

<br>

전체 표: `results/train_set/0_eda/tab_describe.csv`

| 변수 | 중앙값 | 99% | 최대 | 특이점 |
|---|---|---|---|---|
| `tx_cnt` | 16 | 29 | 61 | 0건 205명 (기준일 이전 결제 없음) |
| `tenure_days` | 998 | 4,399 | 4,695 | **음수 72명 (최소 -44)** → 가입일이 기준일(02-01) 이후 |
| `last_plan_days` | 30 | 200 | 450 | 8~30일 플랜이 97% |
| `secs_30d_sum` | 67,336 | 822,295 | 2,562,719 | 오른쪽 꼬리 김 |
| `secs_trend_14d` | 0 | 130,894 | 1,007,777 | 음수 45.6% (청취 감소, 정상) |
| `days_since_last_log` | 1 | 476 | 760 | 오른쪽 꼬리 김 |
| `*_mean` (일 청취 시간) | — | — | 86,400 | 하루(86,400초) 상한으로 잘라냄 |

- **원본 이상치:** user_logs `total_secs`는 하루 청취 시간이라 0~86,400초 밖의 값은 기록 오류 → `np.clip(0, 86400)`으로 잘라냄 (최종 `*_mean` 최대값이 정확히 86,400인 것이 클리핑이 실제로 적용된 흔적) 🔎 원본 범위 밖 값 개수는 미집계
- **원본 결제 이상:** `payment_plan_days = 0` 4.0%, `plan_list_price = 0` 7.0%, 만료일 < 결제일 0.7% → 0일 플랜은 일당 가격 계산 시 0 나눗셈을 피하려고 NaN 처리 후 0 대체
- **범주형:** `city` 21개 (1번 52%), `registered_via` 5개 (7번 55%, 9번 27%)

</details>

<details>
<summary><b>타깃 분포 · 불균형</b></summary>

<br>

**그림 2** 타깃 분포

![타깃 분포](../results/train_set/0_eda/fig01_target.png)

- 유지 93,403명 · 이탈 6,597명 (6.60%) → **유지:이탈 = 14.2 : 1**
- **심각도 판단:** 모두 "유지"로 찍어도 정확도 93.4% → Accuracy는 의미 없음. 소수 클래스 성능을 직접 보는 **PR-AUC · Recall**을 주 지표로 채택 (근거: [metric_rationale.md](../reports/metric_rationale.md))

</details>

<details>
<summary><b>상관관계</b></summary>

<br>

**그림 3** 상관 히트맵

![상관관계](../results/train_set/0_eda/fig05_corr_heatmap.png)

- 순위 기반 **Spearman** 사용: 꼬리가 긴 변수가 많아 Pearson은 극단값에 끌려감
- |ρ| ≥ 0.8 쌍 14개 (`tab_high_corr.csv`) — 대부분 **청취 시간 7·14·30일 합계·평균끼리** (0.84~0.95), `ration_almost` vs `ratio_25` -0.88
- 해석: 같은 행동을 기간만 바꿔 잰 변수라 당연히 높음. 트리 모델은 다중공선성에 영향이 적어 유지, 로지스틱은 규제(C)로 대응. 확인 실험: 청취량 중복 6개를 빼도 최종 모델 test PR-AUC 0.529 → 0.530으로 같음 → 16개로 줄여도 됨

</details>

<details>
<summary><b>EDA 결과 · 품질 문제 정리</b></summary>

<br>

| # | 발견 | 근거 | 조치 |
|---|---|---|---|
| 1 | 심한 클래스 불균형 | 14.2 : 1 | 층화 분할·층화 CV · PR-AUC 기준 · 임계값 조정 |
| 2 | gender · bd 품질 불량 | 결측 65% · 무효 67% | 변수 제외 |
| 3 | 0이 결측을 겸함 | NaN 0, 로그 없는 회원 1.3% | 0 유지 (트리는 분기로 구분) · 구분 변수 추가는 개선안 |
| 4 | 긴 꼬리 분포 | 청취 시간 99% vs 최대 3배 | 로지스틱만 `signed_log1p` 변환 |
| 5 | 기간만 다른 변수 간 고상관 | ρ 0.84~0.95 | 유지 (제외해도 성능 같음 확인) |
| 6 | `last_ok_renew` 단독 AUC 0.93 (기준일 2/28) | 그림 6 · 1-6 | 기준일 1/31로 수정 → 0.82 |

</details>

---

## 1-4. 주요 변수 분석

<details>
<summary><b>체크리스트</b> (8/8)</summary>

- [x] 주요 변수 그룹 구분
- [x] 변수별 의미 및 데이터 출처 확인
- [x] 변수별 생성 방식 및 계산 기준 확인
- [x] 이탈 고객과 유지 고객 간 변수 분포 비교
- [x] 이탈 고객에게서 나타나는 주요 패턴 확인
- [x] 유지 고객에게서 나타나는 주요 패턴 확인
- [x] 이탈 예측에 유용할 것으로 판단되는 변수 선정
- [x] 주요 변수 분석 결과 및 해석 작성

</details>

<details>
<summary><b>변수 그룹 (22개)</b></summary>

<br>

| 그룹 | 변수 | 출처 | 분석 목적 |
|---|---|---|---|
| 결제 정보 | `tx_cnt`, `daily_plan_price`, `is_discounted` | transactions | 결제 행동 |
| 갱신 정보 | `last_ok_renew`, `cancel_ratio`, `last_plan_days` | transactions | 구독 유지 패턴 |
| 청취 행동 | `secs_7d/14d/30d_sum·mean`, `ration_almost`, `ratio_25`, `unique_mean`, `monthly_total_sec_mean` | user_logs | 이용 활성도 |
| 이용 기간 | `tenure_days`, `total_day` | members · user_logs | 회원 생애주기 |
| 이용 공백 | `days_since_last_log`, `secs_trend_14d` | user_logs | 이탈 징후 |
| 회원 속성 | `city`, `registered_via` | members | 지역·가입 경로 |

계산식은 1-6 표 참고

</details>

<details>
<summary><b>이탈 vs 유지 비교</b></summary>

<br>

**그림 4** 이탈 vs 유지 분포

![분포 비교](../results/train_set/0_eda/fig03_hist_by_churn.png)

**그림 5** 범주별 이탈률

![그룹별 이탈률](../results/train_set/0_eda/fig04_churn_rate_by_group.png)

| 변수 | 유지 중앙값 | 이탈 중앙값 | 유지 평균 | 이탈 평균 |
|---|---|---|---|---|
| `last_ok_renew` | 1 | 0 | 0.90 | 0.26 |
| `tx_cnt` | 17 | 9 | 15.8 | 10.5 |
| `days_since_last_log` | 1 | 1 | 22.9 | 31.1 |
| `secs_7d_sum` | 13,122 | 10,108 | 26,011 | 22,206 |
| `secs_trend_14d` | 0 | 0 | -2,507 | -1,584 |
| `last_plan_days` | 30 | 30 | 33.0 | 72.7 |
| `cancel_ratio` | 0 | 0 | 0.014 | 0.025 |

- 기준일을 1/31로 고친 뒤에는 청취 변수의 이탈 · 유지 차이가 작아짐 (2/28 기준에서 보이던 "이탈자 최근 청취 0"은 2월 미갱신 후 청취가 끊긴 **결과**였음)

전체: `tab_churn_vs_stay.csv`

</details>

<details>
<summary><b>패턴 해석 · 유용 변수 선정</b></summary>

<br>

**이탈 고객 패턴**
- 마지막 결제가 자동 갱신이 아니거나 해지됨 → 이탈률 **34.6%** (전체의 5배)
- 결제 횟수가 적음 (중앙값 9회 vs 17회) = 가입 초기 회원
- 7일 이하 단기 플랜(54%) · 90일 초과 장기 플랜(47%) 사용자 — 일반 30일 자동 결제 흐름에서 벗어난 회원
- 가입 경로 3·4번 (13.5%·17.4%)
- 청취 공백은 약한 신호: 마지막 청취 후 30일 넘음 8.0% vs 기준일 당일 청취 6.0% · 최근 7일 청취 0이면 7.9% vs 6.3%

**유지 고객 패턴**
- 자동 갱신 유지 (이탈률 2.0%) · 8~30일 플랜 (5.2%) · 가입 경로 7번 (3.1%)

**유용 변수 선정** (단일 변수 AUC 강도, 그림 6)


![단일 변수 AUC](../results/train_set/0_eda/fig06_single_auc.png)

| 순위 | 변수 | AUC 강도 | 최종 모델 SHAP 순위 (catboost_tuned) |
|---|---|---|---|
| 1 | `last_ok_renew` | 0.822 | 1 |
| 2 | `tx_cnt` | 0.678 | 3 |
| 3 | `daily_plan_price` | 0.582 | 4 |
| 4 | `city` | 0.572 | 10위 밖 |
| 5 | `last_plan_days` | 0.568 | 10위 밖 |

- 단일 분석과 모델(SHAP) 상위 변수가 대부분 겹침 → **갱신 상태 · 결제 이력 · 요금**이 핵심
- 청취 변수는 단독으로는 약하지만(0.51~0.54) 모델 안에서는 `secs_30d_sum`이 SHAP 2위 → 결제 변수와 함께 쓰일 때 보조 신호
- `is_discounted`(0.500), `ratio_25`(0.505)는 단독 구분력이 거의 없음 → 제외 후보 (빼도 성능 같음 확인)

</details>

---

## 1-5. 데이터 전처리 과정

<details>
<summary><b>체크리스트</b> (18/18)</summary>

- [x] 모델 학습에 불필요한 컬럼 확인
- [x] 불필요한 컬럼 제거
- [x] 중복 데이터 처리 기준 수립
- [x] 중복 데이터 처리
- [x] 결측치 처리 방식 결정
- [x] 결측치 처리 적용
- [x] 실제 0과 결측치 구분 여부 검토
- [x] 데이터 타입 변환
- [x] 범주형 변수 인코딩 방식 결정
- [x] 범주형 변수 인코딩 적용
- [x] 수치형 변수 스케일링 필요성 검토
- [x] 수치형 변수 처리 적용
- [x] 이상치 처리 필요성 검토
- [x] 이상치 처리 기준 및 방법 기록
- [x] 클래스 불균형 대응 전략 검토
- [x] 데이터 누수 가능성 확인
- [x] Train과 Validation/Test 간 전처리 누수 방지
- [x] 전처리 방법별 선택 근거 작성

</details>

<details>
<summary><b>단계별 처리 · 근거</b></summary>

<br>

전처리는 **2단계**: ① 원본 → 회원별 변수 집계 (`data/data_load.py`, 공통) ② 모델 입력 직전 변환 (`models/*.py`의 `make_model` Pipeline, 모델별)

| 항목 | 처리 | 근거 |
|---|---|---|
| 불필요 컬럼 | `gender`, `bd` 제외 / 원본 날짜·ID 원값은 집계 후 버림 / 숫자 아닌 열·상수 열·완전 중복 열 자동 제외 (`common/data.py`) | 결측·무효 65~67% · 날짜 원값은 그대로 쓰면 의미 없음 |
| 중복 | 회원 ID 기준 1행 (`drop_duplicates("msno")`), 변수값만 같은 다른 회원은 유지 | 분석 단위 = 회원 |
| 결측 | 집계 기록 없음 → 0 (횟수·합계·비율), members 없는 회원 → 표본에서 제외 🔎 | 0 = "해당 행동 없음"으로 의미가 통함 · 가입 정보는 0으로 채우면 잘못된 값이 됨 |
| 0 vs 결측 구분 | **구분하지 않음** (검토 결과) | 로그가 전혀 없는 회원은 1.3%뿐 · 트리 모델은 0을 별도 분기로 학습 가능. `has_log` 표시 변수를 넣어 본 실험에서도 성능 변화 없음 |
| 타입 변환 | 날짜 정수 → datetime (경과일 계산), 숫자 문자열 → `pd.to_numeric(errors="coerce")` | 계산 가능하게 |
| 범주 인코딩 | 트리(XGB·RF·LGBM): 정수 코드 그대로 / CatBoost: 범주 지정(`cat_features`, 순서 기반 타깃 통계) / 로지스틱: 원핫 (100명 미만 범주는 "기타"로 묶음) | 트리는 분기로 처리 가능, 선형 모델은 코드 크기를 크기로 오해 |
| 스케일링 | 트리: 안 함 / 로지스틱: `signed_log1p` → 표준화 | 트리는 순서만 봄 · 로지스틱은 단위·꼬리에 민감 |
| 이상치 | `total_secs`를 [0, 86400]초로 자름 · 그 외 극단값은 유지 | 하루를 넘는 청취는 물리적으로 불가능 → 오류 · 나머지 극단값(헤비 유저)은 실제 행동 |
| 불균형 | 행 재샘플링(SMOTE·언더샘플링) **하지 않음** → 층화 분할 + PR-AUC 튜닝 + 임계값 조정, 가중치(`class_weight`, `scale_pos_weight`)는 튜닝 후보 | 재샘플링은 확률을 왜곡하고 CV 안에서만 해야 해 누수 위험 · 실험 결과 가중 · 언더샘플링 모두 PR-AUC 개선 없음 (xgb_base 0.515 → 0.501~0.509) |

</details>

<details>
<summary><b>누수 방지</b></summary>

<br>

| 누수 종류 | 방지 방법 | 위치 |
|---|---|---|
| 미래 정보 | 모든 변수를 2017-01-31 이전 기록만으로 집계 (공식 라벨 코드 historyCutoff와 같음) | `data_load.py` `DEFAULT_CUTOFF_DATE` |
| 정답을 직접 알려주는 변수 | `days_to_expire` 같은 변수가 있으면 실행 중단 | `config.LEAK_COLS` |
| train · test 섞임 | 분할 파일 고정, 겹치면 중단 (`assert`) | `common/data.py` |
| 전처리 누수 | 스케일러·대치값 등을 **CV fold마다 train 부분에만 fit** (Pipeline 안에서 처리) | `models/*.py` `make_model` |
| 튜닝·임계값 누수 | test는 튜닝·임계값에 쓰지 않음. 임계값은 OOF로 결정, test는 최종 1회만 | `common/train.py`, `analysis/final.py` |
| 의심 변수 탐지 | 단일 변수 AUC ≥ 0.9 또는 0 그룹 이탈률 ≥ 3배면 경고 | `analysis/check_data.py` |

</details>

---

## 1-6. 피처 엔지니어링

<details>
<summary><b>체크리스트</b> (13/13)</summary>

- [x] 기존 변수에서 파생변수 생성 가능성 검토
- [x] 최근 이용 행동 기반 변수 생성
- [x] 최근 7일 청취량 변수 생성
- [x] 최근 14일 청취량 변수 생성
- [x] 최근 30일 청취량 변수 생성
- [x] 결제·갱신 주기 기반 변수 생성
- [x] 마지막 청취 후 경과일 변수 생성
- [x] 청취량 변화 및 이용 공백 변수 생성
- [x] 파생변수별 계산 수식 정리
- [x] 파생변수의 기간 및 기준 정리
- [x] 파생변수 생성 전후 데이터 비교
- [x] 생성한 피처가 예측 시점 이후의 정보를 포함하지 않는지 확인 (겹침 발견 → 기준일 수정 완료, 아래)
- [x] 최종 피처 목록 및 변수 설명 정리

</details>

<details>
<summary><b>최종 피처 목록 · 계산식</b> (22개)</summary>

<br>

기준일 = 2017-01-31, `days_ago` = 기준일 − 기록일

| # | 변수 | 계산식 | 기간 | 출처 |
|---|---|---|---|---|
| 1 | `tx_cnt` | 결제 건수 | 전체 (2015-01~) | tx |
| 2 | `cancel_ratio` | `is_cancel` 평균 | 전체 | tx |
| 3 | `is_discounted` | 실결제 < 정가인 결제가 한 번이라도 있으면 1 | 전체 | tx |
| 4 | `last_plan_days` | 마지막 결제의 `payment_plan_days` | 마지막 결제 | tx |
| 5 | `daily_plan_price` | 마지막 결제 `plan_list_price / payment_plan_days` | 마지막 결제 | tx |
| 6 | `last_ok_renew` | 마지막 결제가 `is_auto_renew=1` 이고 `is_cancel=0` 이면 1 | 마지막 결제 | tx |
| 7 | `tenure_days` | 2017-02-01 − 가입일 | — | members |
| 8 | `registered_via` | 가입 경로 코드 | — | members |
| 9 | `city` | 도시 코드 | — | members |
| 10~15 | `secs_{7,14,30}d_sum` / `_mean` | 최근 N일(`days_ago < N`) `total_secs` 합계 / 청취한 날 평균 | 최근 7·14·30일 | logs |
| 16 | `secs_trend_14d` | 최근 14일 합계 − 직전 14일(14~27일 전) 합계 | 최근 28일 | logs |
| 17 | `days_since_last_log` | 마지막 청취일의 `days_ago` | 전체 | logs |
| 18 | `ration_almost` | 일별 (`num_985`+`num_100`) / 전체 재생 곡 수의 평균 = 끝까지 들은 비율 | 전체 | logs |
| 19 | `ratio_25` | 일별 `num_25` / 전체 재생 곡 수의 평균 = 25% 미만에서 넘긴 비율 | 전체 | logs |
| 20 | `unique_mean` | 일별 `num_unq` 평균 | 전체 | logs |
| 21 | `total_day` | 청취한 날 수 | 전체 | logs |
| 22 | `monthly_total_sec_mean` | 전체 `total_secs` 합계 / `total_day` (이름과 달리 **일평균**) | 전체 | logs |

**설계 근거**
- 7·14·30일 창: "최근 이용이 줄었는가"를 짧은·중간·긴 기간으로 동시에 봄
- `secs_trend_14d`: 절대량이 아닌 **변화**를 봐서 원래 적게 듣는 회원과 줄어든 회원을 구분
- 마지막 결제 기준 변수: 이탈 직전의 구독 상태를 가장 잘 반영

</details>

<details>
<summary><b>생성 전후 비교</b></summary>

<br>

| 단계 | 단위 | 크기 |
|---|---|---|
| 원본 transactions | 결제 1건 | 2,155만 행 × 9열 |
| 원본 user_logs | 회원·날짜 1일 | 3.9억 행 × 9열 |
| 원본 members_v3 | 회원 | 677만 행 × 6열 |
| 원본 train | 회원 | 99.3만 행 × 2열 |
| **최종 train_set** | **회원** | **10만 행 × 23열** (타깃 1 + 변수 22, 인덱스 `msno`) |

- 이벤트 단위(결제·일별 로그) → 회원 단위 1행으로 집계
- 원본 컬럼 중 그대로 쓴 것은 `city`, `registered_via`, `is_churn` 3개, 나머지 변수 20개는 집계로 새로 만듦, `gender`·`bd`는 제외
- **파생 효과 (최종 모델 설정, test):** 원본에 가까운 변수 7개만 쓰면 Recall 0.77에서 Precision 0.17 · 연락 30% → 파생 포함 22개는 Precision 0.34 · 연락 15% (같은 이탈자를 연락 인원 절반으로 잡음)

</details>

<details>
<summary><b>예측 시점 이후 정보 점검 — 누수 발견 · 수정</b></summary>

<br>

**결론: 처음 기준일(02-28)은 라벨 판정 기간과 겹쳤고, 공식 기준일(01-31)로 고쳐 해결했다.**

- **문제:** train v1 라벨은 "2월 만료 → 만료 후 30일 안에 재결제했는가". 기준일을 02-28로 두면 2월 중 갱신 결제(= 정답 사건)가 변수에 들어감
- **근거 1 — 02-28 시점 만료일로 나눈 이탈률** (train v1 전체 99만 명 · `archive/sample_set_before_leak_fix/0_eda/raw_label_overlap.csv`)

| 02-28 시점 최대 만료일 | 회원 수 | 이탈률 |
|---|---|---|
| 03-01 이후 (= 이미 2월에 갱신) | 901,186 | **1.8%** |
| 02-28 이전 | 91,745 | **51.2%** |

- **근거 2 — 같은 회원, 기준일만 바꾼 `last_ok_renew`** (train v1 99만 명)

| 기준일 | 단독 AUC | `last_ok_renew=1` 이탈률 | `=0` 이탈률 |
|---|---|---|---|
| 02-28 (수정 전) | 0.933 | 0.37% | 43.7% |
| **01-31 (수정 후, 공식 historyCutoff)** | **0.808** | 2.18% | 36.0% |

- **수정:** `data/data_load.py` 기준일 01-31 · 가입 기간 기준 02-01 → `data/train_set.csv` 재생성 (10만 명 표본 `train_set` 단독 AUC 0.822)
- **효과:** 내부 점수는 현실적으로 내려가고(PR-AUC 0.83 → 0.53), 실제 Kaggle 제출 점수는 좋아짐 (Private Log Loss 0.124 → 0.110) → 수정 전 점수가 부풀려져 있었다는 확인
- 누수를 고친 뒤에도 `last_ok_renew`는 단독 AUC 0.82로 가장 강한 변수 → 변수 삭제가 아니라 기준일 수정이 맞는 대응
- Kaggle 제출용 변수는 같은 간격으로 기준일 03-31 (4월 만료 회원) 사용

</details>

---

## 1-7. 데이터셋 분리 및 최종 산출물

<details>
<summary><b>체크리스트</b> (14/14 · 첨부 5/5)</summary>

- [x] Train / Test 분리 기준 결정
- [x] 데이터 분리 비율 및 방식 기록
- [x] 타깃 분포가 적절히 유지되는지 확인
- [x] 최종 학습 데이터 행 개수 확인
- [x] 최종 평가 데이터 행 개수 확인
- [x] 최종 데이터 컬럼 수 확인
- [x] 최종 피처 목록 정리
- [x] 전처리 파이프라인 정리
- [x] 최종 전처리 데이터 파일명 확인
- [x] 전처리 코드 저장
- [x] 전처리 전후 비교표 작성
- [x] 최종 데이터셋 명세 작성
- [x] 주요 EDA 그래프 첨부
- [x] 보고서 내용과 실제 코드·데이터 결과 일치 여부 확인

첨부: [x] 전처리 코드 · [x] 전후 비교표 · [x] 데이터셋 명세 · [x] EDA 그래프 · [x] 피처 목록

</details>

<details>
<summary><b>분리</b></summary>

<br>

| 구분 | 행 | 이탈 | 이탈률 | 용도 |
|---|---|---|---|---|
| train | 70,000 | 4,618 | 6.597% | 학습 · 5-fold 층화 CV · 튜닝 · 임계값 |
| test | 30,000 | 1,979 | 6.597% | 최종 모델 1회 평가 |

- **방식:** `train_test_split(test_size=0.3, stratify=is_churn, random_state=42)` → `data/train_set_split.csv`로 고정 저장
- **근거:** 이탈 6.6%라 무작위 분할 시 세트별 이탈률이 흔들림 → 층화로 동일 비율 유지. 7:3은 test 이탈자를 약 2천 명 확보해 Recall·Precision을 안정적으로 재기 위함. 분할 파일을 고정해 전 모델이 같은 회원으로 비교
- **검증:** train 안에서 `StratifiedKFold(5, shuffle=True, random_state=42)`, 회원 ID 순 정렬 → 전 모델 같은 fold

</details>

<details>
<summary><b>최종 데이터셋 명세 · 파이프라인 · 파일</b></summary>

<br>

| 항목 | 값 |
|---|---|
| 파일 | `data/train_set.csv` (공유 드라이브, git 제외) · 분할 `data/train_set_split.csv` |
| 크기 | 100,000행 × 24열 (첫 열 = 회원 ID `msno`, 타깃 `is_churn`, 변수 22개) |
| 버전 | `train_set@792d4983` (md5 앞 8자리, 결과 json의 `features`에 자동 기록) |
| 결측 | 0 |
| 타깃 | 이탈 6,597명 (6.60%) |

```
원본 (Kaggle v1 + members_v3)
 └ data/Sampling.py        층화 추출
 └ data/data_load.py       기준일 01-31 · 회원별 집계 22개 · 기록 없음 0 · total_secs [0, 86400]
   → data/train_set.csv
 └ analysis/check_data.py  품질·누수 점검 → results/train_set/0_data_check.csv
 └ common/data.py          분할 고정 · ID 정렬 · 누수·중복 열 검사
 └ models/*.py make_model  모델별 변환 (CV fold 안에서만 fit)
```

| 첨부 | 위치 |
|---|---|
| 전처리 코드 | `data/data_load.py`, `data/Sampling.py`, `common/data.py`, `models/*.py` |
| 데이터 점검표 | `results/train_set/0_data_check.csv` |
| EDA 그래프·표 | `results/train_set/0_eda/` (`reports/1_eda.ipynb`) |
| 피처 목록 | 이 문서 1-6 |

- **보고서-코드 일치 확인:** 본문 수치는 위 노트북·스크립트를 2026-12-11에 실행한 결과. 데이터가 바뀌면 노트북을 다시 실행해 갱신

</details>

---

## 한계 · 확인 필요 🔎

- [ ] 10만 명 표본 추출 방식(추출 인원·시드·members 없는 회원 제외 여부) 데이터 담당자 확인
- [x] 라벨 기간 겹침 → 기준일 01-31로 수정 완료 (1-6)
- [ ] transactions 완전 중복 3,339행 처리 기준 확정
- [x] 로그 없음 표시 변수(`has_log`) → 실험 결과 성능 변화 없어 미추가

---

## 📎 참고 자료 · 근거 문헌 · 링크

<details>
<summary><b>데이터 출처 · 대회 자료</b></summary>

<br>

| 자료 | 링크 | 이 문서에서 쓰인 곳 |
|---|---|---|
| Kaggle *WSDM - KKBox's Churn Prediction Challenge* (대회 개요·평가 방식) | https://www.kaggle.com/c/kkbox-churn-prediction-challenge | 1-1 데이터 출처, 1-2 이탈 정의(만료 후 30일 내 재구독 없음) |
| 같은 대회 데이터 설명 페이지 (파일·컬럼 정의, v1/v2 차이) | https://www.kaggle.com/c/kkbox-churn-prediction-challenge/data | 1-1 원본 파일·컬럼 의미, `members_v3`·`transactions`·`user_logs` 역할 |

</details>

<details>
<summary><b>근거 논문 · 교재</b> (본문 결정 ↔ 근거)</summary>

<br>

| 본문 결정 | 근거 문헌 | 핵심 내용 |
|---|---|---|
| 예측 시점 이후 정보 점검 (1-5 누수 방지, 1-6 누수 발견 · 수정) | Kaufman, S. et al. (2012). Leakage in Data Mining: Formulation, Detection, and Avoidance. *ACM TKDD*, 6(4). | "예측 시점에 알 수 없는 정보"가 변수에 섞이면 검증 성능이 실제보다 높게 나옴 → 단일 변수 성능이 지나치게 높으면 누수 의심 |
| 〃 | Kapoor, S. & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9). | 누수 유형 분류 (시간 누수, 전처리 누수 등) → 점검 항목으로 사용 |
| 전처리는 fold 안에서만 fit (1-5 누수 방지) | scikit-learn 공식 문서 *Common pitfalls and recommended practices* | 스케일링·대치를 전체 데이터에 먼저 하면 검증 정보가 새어 들어감 → Pipeline 사용 권장 |
| 층화 분할·층화 5-fold (1-7) | Kohavi, R. (1995). A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection. *IJCAI*. | 층화 교차 검증이 분산이 작고, 5~10 fold가 편향·분산 균형 |
| 결측 처리·결측 표시 변수 (1-3 결측치, 1-5) | Little, R. J. A. & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley. | 결측이 무작위가 아니면(예: 로그 없음 = 이용 안 함) 결측 자체가 정보 → 0 채움·결측 표시의 근거 |
| 이상치 확인 방식 (1-3 기초 통계) | Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley. | 분위수·상자그림으로 극단값 확인 → 오류(물리적으로 불가능)와 실제 극단 행동을 구분 |
| Spearman 상관 사용 (1-3 상관관계) | Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology*, 15(1). | 순위 기반이라 꼬리 긴 분포·극단값에 덜 민감 |
| 트리 모델은 스케일링 안 함 (1-5) | Grinsztajn, L. et al. (2022). Why do tree-based models still outperform deep learning on tabular data? *NeurIPS Datasets and Benchmarks*. | 트리는 값의 순서로만 나눔 → 단조 변환·스케일에 영향 없음, 정형 데이터에서 트리 앙상블이 강함 |
| 불균형: PR-AUC 사용 (1-3 타깃 분포) | Saito, T. & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLoS ONE*, 10(3). | 소수 클래스가 적을 때 ROC는 낙관적, PR이 실제 탐지 성능을 더 잘 보여줌 |
| 불균형: 재샘플링 안 함 (1-5) | van den Goorbergh, R. et al. (2022). The harm of class imbalance corrections for risk prediction models. *JAMIA*, 29(9). | 언더·오버샘플링·SMOTE가 판별력은 못 올리고 확률을 부풀림 |
| 〃 | Chawla, N. V. et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16. | SMOTE 원리 (검토 후 미채택 — 범주형 보간 문제) |
| 〃 | Dal Pozzolo, A. et al. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. *IEEE SSCI*. | 언더샘플링하면 확률이 치우침 → 보정식 필요 |
| 이탈 예측의 비즈니스 목적·변수 구성 (1-1, 1-4) | Neslin, S. A. et al. (2006). Defection Detection: Measuring and Understanding the Predictive Accuracy of Customer Churn Models. *Journal of Marketing Research*, 43(2). | 이탈 모델 비교 대회 분석 — 최근 이용·결제 행동 변수가 핵심, 상위 10% lift로 평가 |
| 〃 | Verbeke, W. et al. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research*, 218(1). | 이탈 예측은 정확도보다 "연락 비용 대비 이익"으로 평가해야 함 |

</details>

<details>
<summary><b>프로젝트 내부 자료</b></summary>

<br>

| 자료 | 위치 | 내용 |
|---|---|---|
| EDA 노트북 | [reports/1_eda.ipynb](../reports/1_eda.ipynb) | 이 문서의 그림·표 생성 (`results/train_set/0_eda/`) |
| 데이터 점검 스크립트 | [analysis/check_data.py](../analysis/check_data.py) | 누수 의심·0 비율·음수 점검 → `0_data_check.csv` |
| 전처리 코드 | [data/data_load.py](../data/data_load.py), [data/Sampling.py](../data/Sampling.py), [common/data.py](../common/data.py) | 집계·표본 추출·분할 고정 |
| 평가 지표·임계값 근거 | [reports/metric_rationale.md](../reports/metric_rationale.md) | Recall 0.75 · 지표 순서 · 클래스 가중 실험 |
| 학습 결과서 (다음 단계) | [docs/training_report.md](training_report.md) | 모델 비교·불균형 실험·변수 의존도(`last_ok_renew` 제외 시 xgb_base PR-AUC 0.515 → 0.403) |
| 팀 모델링 규칙 | [docs/MODELING.md](MODELING.md) | 공통 분할·CV·지표·실행 방법 |

</details>
