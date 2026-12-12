# 변수 정의서

원본 4개 테이블(회원 · 결제 · 청취 · 정답)을 **회원 1명 = 1줄**로 요약해 최종 변수 22개를 만듦.

- 구성: 파생 20개 + 원본 그대로 2개 (`city`, `registered_via`)
- 생성 코드: [data/data_load.py](../data/data_load.py)
- 데이터 파일: `data/train_set.csv` (회원 10만 명, 이탈률 6.6%)
- 기준일: 결제 · 청취는 2017-01-31까지, 가입 기간은 2017-02-01 기준 (공식 라벨 코드의 historyCutoff와 같음)
- 결측 처리: 결제 · 청취 기록이 없으면 0 (해당 행동을 하지 않았다는 의미). 예외는 아래 4. 결측 · 범주 처리 참고

[README로 돌아가기](../README.md)

---

## 1. 원본 데이터

출처: Kaggle [WSDM - KKBox's Churn Prediction Challenge / Data](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)

### train.csv — 정답 (99만 명)

| 컬럼 | 정의 | 사용 |
|---|---|---|
| `msno` | 회원 ID | 테이블 연결 키 |
| `is_churn` | 이탈 여부 (1 = 만료 후 30일 안에 재구독 안 함) | 정답 |

### transactions.csv — 결제 · 갱신 거래 (2,100만 행, 결제 1건 = 1줄)

| 컬럼 | 정의 | 사용 |
|---|---|---|
| `msno` | 회원 ID | 연결 키 |
| `payment_method_id` | 결제 수단 코드 | 미사용 (코드 종류 많고 의미 불명확) |
| `payment_plan_days` | 요금제 기간 (일) | `tx_cnt` · `last_plan_days` · `daily_plan_price` |
| `plan_list_price` | 요금제 정가 (NT$) | `daily_plan_price` · `is_discounted` |
| `actual_amount_paid` | 실제 결제 금액 (NT$) | `is_discounted` |
| `is_auto_renew` | 자동 갱신 여부 | `last_ok_renew` |
| `transaction_date` | 거래일 | 기준일 필터 · 정렬 |
| `membership_expire_date` | 멤버십 만료일 | 정렬 |
| `is_cancel` | 해지 거래 여부 | `cancel_ratio` · `last_ok_renew` |

### user_logs.csv — 일별 청취 기록 (4억 행 · 30GB, 회원 하루 = 1줄)

| 컬럼 | 정의 | 사용 |
|---|---|---|
| `msno` | 회원 ID | 연결 키 |
| `date` | 청취 날짜 | 기간 집계 · `days_since_last_log` · `total_day` |
| `num_25` | 곡 길이의 25% 미만 재생한 곡 수 | `ratio_25` · `ration_almost` |
| `num_50` | 25 ~ 50% 재생한 곡 수 | 비율 분모 |
| `num_75` | 50 ~ 75% 재생한 곡 수 | 비율 분모 |
| `num_985` | 75 ~ 98.5% 재생한 곡 수 | `ration_almost` |
| `num_100` | 98.5% 이상 재생한 곡 수 | `ration_almost` |
| `num_unq` | 고유 곡 수 | `unique_mean` |
| `total_secs` | 총 청취 시간 (초) | 청취량 변수 9개 |

### members_v3.csv — 가입 정보 (677만 명)

| 컬럼 | 정의 | 사용 |
|---|---|---|
| `msno` | 회원 ID | 연결 키 |
| `city` | 거주 도시 코드 | 원본 그대로 |
| `bd` | 나이 | 미사용 (이상값 67%) |
| `gender` | 성별 | 미사용 (결측 65%) |
| `registered_via` | 가입 경로 코드 | 원본 그대로 |
| `registration_init_time` | 가입일 | `tenure_days` |

---

## 2. 최종 변수 22개

### 유형 정의

| 유형 | 정의 | 예 |
|---|---|---|
| 원본 그대로 | 원본 값을 바꾸지 않고 사용 | `city` |
| 마지막 값 | 여러 건 중 마지막 1건의 값으로 요약 (집계형 파생) | `last_plan_days` |
| 조건 조합 | 둘 이상 컬럼의 조건을 묶어 0/1로 표시 | `last_ok_renew` |
| 개수 · 비율 | 건수, 또는 특정 건수 ÷ 전체 건수 | `tx_cnt` · `cancel_ratio` |
| 나눗셈 | 두 값의 비 | `daily_plan_price` |
| 기간 집계 | 기준일로부터 N일 안의 합 · 평균 | `secs_7d_sum` |
| 기간 차이 | 최근 구간 − 직전 구간 | `secs_trend_14d` |
| 전체 평균 | 전체 기록의 평균 | `unique_mean` |
| 날짜 계산 | 두 날짜의 차이 (일) | `tenure_days` |

### 결제 (6개)

| 변수 | 구분 | 유형 | 계산식 | 단위 | 단독 AUC |
|---|---|---|---|---|---|
| `last_ok_renew` | 파생 | 조건 조합 | 마지막 결제가 `is_auto_renew` = 1 **그리고** `is_cancel` = 0 이면 1 | 0/1 | 0.82 |
| `tx_cnt` | 파생 | 개수 | 회원별 결제 건수 | 건 | 0.68 |
| `cancel_ratio` | 파생 | 비율 | 해지 결제 수 ÷ 전체 결제 수 | 0 ~ 1 | 0.53 |
| `daily_plan_price` | 파생 | 나눗셈 | 마지막 결제의 `plan_list_price` ÷ `payment_plan_days` | NT$/일 | 0.58 |
| `last_plan_days` | 파생 | 마지막 값 | 거래일 · 만료일 순 정렬 후 마지막 결제의 `payment_plan_days` | 일 | 0.57 |
| `is_discounted` | 파생 | 조건 조합 | `actual_amount_paid` < `plan_list_price` 인 결제가 1건 이상이면 1 | 0/1 | 0.50 |

### 청취량 (9개)

| 변수 | 구분 | 유형 | 계산식 | 단위 | 단독 AUC |
|---|---|---|---|---|---|
| `secs_7d_sum` | 파생 | 기간 집계 | 기준일로부터 7일 안의 `total_secs` 합 | 초 | 0.54 |
| `secs_14d_sum` | 파생 | 기간 집계 | 14일 안의 합 | 초 | 0.54 |
| `secs_30d_sum` | 파생 | 기간 집계 | 30일 안의 합 | 초 | 0.54 |
| `secs_7d_mean` | 파생 | 기간 집계 | 7일 안에서 청취한 날의 하루 평균 | 초 | 0.53 |
| `secs_14d_mean` | 파생 | 기간 집계 | 14일 안에서 청취한 날의 하루 평균 | 초 | 0.53 |
| `secs_30d_mean` | 파생 | 기간 집계 | **최근 30일** 안에서 청취한 날의 하루 평균 | 초 | 0.51 |
| `secs_trend_14d` | 파생 | 기간 차이 | 최근 14일 합 − 그 직전 14일 합 (음수 = 최근에 덜 들음) | 초 | 0.51 |
| `total_day` | 파생 | 개수 | 청취 기록이 있는 날 수 | 일 | 0.55 |
| `monthly_total_sec_mean` | 파생 | 전체 평균 | **전체 기간**(2015-01 ~ 기준일) `total_secs` 합 ÷ `total_day` (이름과 달리 일평균) | 초 | 0.52 |

### 청취 습관 (4개)

| 변수 | 구분 | 유형 | 계산식 | 단위 | 단독 AUC |
|---|---|---|---|---|---|
| `days_since_last_log` | 파생 | 날짜 계산 | 기준일 − 마지막 청취일 | 일 | 0.53 |
| `unique_mean` | 파생 | 전체 평균 | 청취한 날의 평균 `num_unq` | 곡 | 0.53 |
| `ration_almost` | 파생 | 비율 | 날짜별 (`num_985` + `num_100`) ÷ 그날 재생 곡 수, 그 비율들의 평균 | 0 ~ 1 | 0.51 |
| `ratio_25` | 파생 | 비율 | 날짜별 `num_25` ÷ 그날 재생 곡 수, 그 비율들의 평균 | 0 ~ 1 | 0.51 |

### 회원 (3개)

| 변수 | 구분 | 유형 | 계산식 | 단위 | 단독 AUC |
|---|---|---|---|---|---|
| `tenure_days` | 파생 | 날짜 계산 | 2017-02-01 − `registration_init_time` | 일 | 0.52 |
| `city` | 원본 | 원본 그대로 | 그대로 (범주) | 코드 | 0.57 |
| `registered_via` | 원본 | 원본 그대로 | 그대로 (범주) | 코드 | 0.55 |

- 단독 AUC: 변수 하나만으로 이탈자를 가르는 힘 (0.5 = 무작위, 1.0 = 완벽)
- 전처리: 하루 청취 시간은 0 ~ 86,400초로 자름 (기록 오류 제거)

---

## 3. 변수 간 관계

| 관계 | 수치 (Spearman) | 판단 |
|---|---|---|
| 같은 기간의 합계 ↔ 평균 | 0.94 (7일 합 · 7일 평균) | 거의 같은 정보. 변수 선택 실험 대상 |
| 기간만 다른 청취 변수끼리 | 0.77 ~ 0.94 | 유지, 모델별 제외 실험 (`DROP`) |
| `secs_30d_mean` ↔ `monthly_total_sec_mean` | 0.73 | 기간이 달라 중복 아님 (최근 30일 vs 전체 기간) |
| `ration_almost` ↔ `ratio_25` | −0.88 | 유지 |
| 단독 구분력 거의 없음 | `is_discounted` 0.50 · `ratio_25` 0.51 | 제외 후보 |

---

## 4. 결측 · 범주 처리

**비율의 분모**
- `ration_almost` · `ratio_25`의 분모: 그날 재생한 곡 수 (`num_25` + `num_50` + `num_75` + `num_985` + `num_100`)
- 계산 방식: 날짜별 비율을 먼저 구한 뒤 평균. 많이 들은 날과 적게 들은 날이 같은 무게
- 재생 곡 수가 0인 날의 비율: 0

**결측 처리**
- 결제 기록 없음: 결제 변수 모두 0
- 청취 기록 없음 (1,306명, 1.3%): 청취 변수 모두 0
  - 한계: `days_since_last_log`도 0이 되어 "기준일 당일 청취"와 구분되지 않음. 트리 모델은 `total_day` = 0으로 구분 가능
  - 개선안: 데이터 재생성 시 최대값으로 채우고 `has_log`(0/1) 변수 추가
- 가입일이 기준일 이후로 기록된 회원 (72명): `tenure_days` 음수 그대로 사용

**범주 변수** (`city` 21종 · `registered_via` 5종)
- 코드 숫자에 크기 · 순서 의미 없음
- 로지스틱 회귀: 원-핫 인코딩 (교차검증 fold마다 학습 데이터로만 학습, [models/logreg.py](../models/logreg.py))
- CatBoost: 범주로 지정 (`cat_features`, [models/cat.py](../models/cat.py))
- 랜덤 포레스트 · XGBoost · LightGBM: 코드 그대로 (트리는 값을 여러 번 나눠 코드별로 구분 가능)

**이름 변경 예정** (데이터 재생성 시)
- `ration_almost` → `ratio_almost` (오타)
- `monthly_total_sec_mean` → `all_secs_daily_mean` (실제 의미는 전체 기간 일평균)
