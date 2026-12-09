# KKBox 고객 이탈 예측 · 리텐션 대시보드

음원 구독 서비스 KKBox 회원의 **다음 달 이탈(재구독 안 함)** 을 예측하고, 이탈 위험 회원·원인·대책을 Streamlit 앱으로 보여 주는 프로젝트

| 데이터 | 최종 모델 | 성능 (test) | 앱 |
|---|---|---|---|
| 회원 100,000명 · 변수 22개 · 이탈률 6.6% · train/test 7:3 | **XGBoost** (`xgb_base`) | PR-AUC 0.828 · Recall 0.813 · Precision 0.667 | 메뉴 5개 (현황 → 위험 회원 → 원인 → 캠페인 → 모델) |

> 모델 담당자는 **[docs/MODELING.md](docs/MODELING.md)**, 앱 담당자는 **[docs/APP_GUIDE.md](docs/APP_GUIDE.md)** 먼저 읽기

---

## 빠른 시작

```bash
git clone <저장소 주소> && cd kkbox-churn
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # macOS xgboost 에러 시: brew install libomp
```

1. 드라이브에서 `sample_set.csv`, `sample_set_split.csv` 받아 `data/`에 넣기
2. 실행

```bash
python models/xgb.py --no-tune     # 모델 학습 (기본 데이터 = sample_set.csv)
streamlit run app/app.py           # 앱 실행
```

---

## 폴더 구조

```
kkbox-churn/
├── common/          팀 공통 규칙 (분할·CV·지표·학습 절차)        🔒 수정 금지 (팀 합의)
├── models/          모델별 정의 logreg · lgbm · xgb · rf        ✏️ 담당자만, '수정 영역'만
├── experiments/     담당자별 실험 노트북 · 보고서                ✏️ 담당자 자유
├── analysis/        점검 · 비교 · 최종 · SHAP · 오분류 · 캐글 제출   ▶️ 실행만
├── notebooks/       integration.ipynb (점검 → 비교 → 최종)
├── app/             Streamlit 앱 (app.py · core.py · views/ 5개 메뉴)
├── data/            변수 생성 코드만 (data_load.py · Sampling.py) ※ 데이터 파일은 드라이브
├── results/sample_set/  실험 점수 · 비교 · 최종 · SHAP · 모델 파일
├── docs/            MODELING.md (모델링 가이드) · APP_GUIDE.md (앱 페이지 안내)
├── .streamlit/      앱 테마 (KKBox 블루)
└── .github/         PR 템플릿
```

---

## 📊 데이터

<details>
<summary><b>원본 데이터</b> — Kaggle WSDM KKBox Churn Prediction (4개 테이블)</summary>

<br>

| 테이블 | 내용 | 키 |
|---|---|---|
| `train.csv` | 회원별 이탈 정답 | msno |
| `transactions.csv` | 결제·갱신 거래 이력 | msno + 거래일 |
| `members_v3.csv` | 가입 정보 | msno |
| `user_logs.csv` | 일별 청취 기록 | msno + 날짜 |

<details>
<summary>train — 정답</summary>

| 변수 | 뜻 | 사용 |
|---|---|---|
| `msno` | 회원 ID (암호화) | 키 |
| `is_churn` | 이탈 = 1 (멤버십 만료 후 30일 안에 재구독 안 함) | 정답 |

</details>

<details>
<summary>transactions — 결제·갱신</summary>

| 변수 | 뜻 | 사용 |
|---|---|---|
| `payment_method_id` | 결제 수단 코드 | – |
| `payment_plan_days` | 요금제 기간 (일) | ✅ |
| `plan_list_price` | 요금제 정가 (NT$) | ✅ |
| `actual_amount_paid` | 실결제액 (NT$) | ✅ |
| `is_auto_renew` | 자동갱신 여부 | ✅ |
| `transaction_date` | 거래일 | ✅ |
| `membership_expire_date` | 멤버십 만료일 | ✅ 정렬용 |
| `is_cancel` | 해지 거래 여부 | ✅ |

</details>

<details>
<summary>members_v3 — 가입 정보</summary>

| 변수 | 뜻 | 사용 |
|---|---|---|
| `city` | 도시 코드 | ✅ |
| `bd` | 나이 (0·음수·1000 이상 등 이상치 많음) | – |
| `gender` | 성별 (결측 많음) | – |
| `registered_via` | 가입 경로 코드 | ✅ |
| `registration_init_time` | 가입일 | ✅ |

</details>

<details>
<summary>user_logs — 일별 청취</summary>

| 변수 | 뜻 | 사용 |
|---|---|---|
| `date` | 청취 날짜 | ✅ |
| `num_25` | 곡 길이 25% 미만 재생한 곡 수 | ✅ |
| `num_50` | 25~50% 재생 | ✅ 분모 |
| `num_75` | 50~75% 재생 | ✅ 분모 |
| `num_985` | 75~98.5% 재생 | ✅ |
| `num_100` | 98.5% 이상 재생 | ✅ |
| `num_unq` | 고유 곡 수 | ✅ |
| `total_secs` | 총 재생 시간 (초, 0~86400으로 자름) | ✅ |

</details>

</details>

<details>
<summary><b>모델 변수 22개</b> — <code>sample_set.csv</code></summary>

<br>

| 항목 | 내용 |
|---|---|
| 회원 | 100,000명 · 이탈 6,597명 (6.6%) · 결측 없음 · `msno` 없음 (행 번호 = 회원 ID) |
| 분할 | `sample_set_split.csv` 고정 · train 70,000 / test 30,000 (층화 7:3) |
| 기준일 | **2017-02-28** 이날까지의 거래·로그만 사용 (가입 기간만 2017-03-01 기준) |
| 생성 코드 | `data/data_load.py` 원본 4개 테이블 → 변수 추출 · `data/Sampling.py` 층화추출·저장 |
| SHAP | 최종 모델 xgb_base 평균 \|SHAP\| 순위 |

| 묶음 | 변수 | 뜻 | 단위 | SHAP |
|---|---|---|---|---|
| 결제·갱신 | `last_ok_renew` | 마지막 거래가 자동갱신 켜짐 + 해지 아님 (1 → 이탈 0.3%, 0 → 41.5%) | 0/1 | **1** |
| | `daily_plan_price` | 마지막 거래 하루 정가 = 정가 ÷ 요금제 기간 | NT$/일 | 4 |
| | `tx_cnt` | 전체 거래 수 | 건 | 2 |
| | `cancel_ratio` | 해지 거래 비율 | 0~1 | 5 |
| | `last_plan_days` | 마지막 거래 요금제 기간 (30 = 월정액) | 일 | |
| | `is_discounted` | 실결제액 < 정가인 거래가 한 번이라도 있음 | 0/1 | |
| 청취량 | `secs_7d_sum` · `secs_14d_sum` · `secs_30d_sum` | 최근 7·14·30일 청취 시간 합 | 초 | – · 9 · – |
| | `secs_7d_mean` · `secs_14d_mean` · `secs_30d_mean` | 같은 기간, 청취한 날 하루 평균 | 초 | 10 · – · 8 |
| | `secs_trend_14d` | 최근 14일 합 − 직전 14일 합 (음수 = 감소) | 초 | |
| | `monthly_total_sec_mean` | 전체 기간 청취 시간 ÷ 청취한 날 수 (이름과 달리 **일평균**) | 초 | |
| | `total_day` | 청취 기록이 있는 날 수 | 일 | 7 |
| 청취 습관 | `days_since_last_log` | 기준일 − 마지막 청취일 | 일 | 3 |
| | `unique_mean` | 청취한 날 평균 고유 곡 수 | 곡 | |
| | `ration_almost` | 75% 이상 들은 곡 비율 (num_985 + num_100) ÷ 전체 재생, 일별 평균 | 0~1 | |
| | `ratio_25` | 25% 미만 듣고 넘긴 곡 비율, 일별 평균 | 0~1 | |
| 가입 정보 | `tenure_days` | 가입 후 지난 날 (기준일 이후 가입은 음수) | 일 | 6 |
| | `registered_via` · `city` | 가입 경로 · 도시 코드 (범주) | 코드 | |

**0 처리 (코드 기준)**
- 거래·로그가 없으면 0으로 채움 → 로그 없는 회원 0.8%는 `days_since_last_log` = 0 (`total_day` = 0으로 구분)
- `daily_plan_price`: 요금제 기간 0이면 0 · `total_secs`: 하루 0~86,400초로 자름

</details>

---

## 🤖 모델링

<details>
<summary><b>공통 기준</b> — 모든 모델이 같은 조건으로 비교됨 (<code>common/</code>)</summary>

<br>

| 항목 | 기준 |
|---|---|
| 분할 | `data/sample_set_split.csv` 고정 · train/test 층화 **7:3** |
| CV | StratifiedKFold 5, shuffle, random_state 42 → 전원 같은 fold |
| 튜닝 | Optuna, CV PR-AUC 최대화 (trial 0 = 기본값) |
| 임계값 | OOF Recall ≥ 0.80 중 가장 높은 값 |
| 비교 | OOF PR-AUC (test는 최종 1회만 공개) |
| 동률 | 1등과 차이 ≤ 1등 fold 표준편차 → log_loss · 속도 · 해석으로 결정 |
| 앙상블 | 상위 2개 가중평균이 단독보다 PR-AUC +0.01 이상일 때만 채택 |
| 전처리 | 모델별 자유, `make_model` 안 Pipeline (fold 안에서만 fit → 누수 없음) |

</details>

<details>
<summary><b>담당 · 파일</b></summary>

<br>

| 모델 | 담당 | 파일 | 상태 |
|---|---|---|---|
| XGBoost | 예준 | `models/xgb.py` | ✅ 기본값 완료 · **현재 최종 모델** |
| 랜덤 포레스트 | 예준 | `models/rf.py` | ✅ 기본값 완료 |
| 로지스틱 회귀 | 기현 | `models/logreg.py` | 기본 틀만 (실험 예정) |
| LightGBM | 지훈 | `models/lgbm.py` | 기본 틀만 (실험 예정) |

각자 `models/{모델}.py`의 **수정 영역**(DROP · BASE · space · make_model)과 `experiments/{모델}/`만 수정

</details>

<details>
<summary><b>실행 순서</b></summary>

<br>

| 단계 | 명령 | 결과 |
|---|---|---|
| 0. 데이터 점검 | `python analysis/check_data.py` | `0_data_check.csv` |
| 1. 기본값 | `python models/{모델}.py --no-tune` | `{모델}_base` |
| 2. 튜닝 | `python models/{모델}.py` | `{모델}_tuned` |
| 3. 추가 실험 | `--tag v2 --note "변경 내용"` | `{모델}_v2` |
| 4. 해석 | `python analysis/shap_report.py --model 이름` · `errors.py --model 이름` | `4_figures/` · `5_errors/` |
| 5. 비교 | `python analysis/compare.py` | `2_compare_*`, 추천 모델 |
| 6. 최종 | `python analysis/final.py` | `3_final/` (test 점수 · 앱용 정의) |
| 7. 캐글 제출 | `python analysis/kaggle_submit.py --model xgb_base` | `kaggle/submission_*.csv` |

공통 옵션: `--data 파일명` · `--dry` (2만 명·3 trials 리허설) · `--n-trials N`

</details>

<details>
<summary><b>결과</b> — XGBoost vs 랜덤 포레스트 (기본값, 튜닝 전)</summary>

<br>

| 모델 | OOF PR-AUC (±std) | OOF log_loss | 학습 시간 | test PR-AUC · Recall · Precision |
|---|---|---|---|---|
| **xgb_base (최종)** | **0.829** (±0.014) | **0.084** | 6.0초 | 0.828 · 0.813 · 0.667 |
| rf_base | 0.827 (±0.011) | 0.086 | 9.7초 | |

- 차이 0.002 < fold 표준편차 → **동률** → log_loss · 속도 우위로 **xgb_base 선택**
- 앙상블(xgb 0.5 + rf 0.5) +0.004 < 0.01 → 미채택 · 임계값 0.237
- 혼동행렬 (test 30,000명): 이탈 1,979명 중 1,608명 탐지 (81%), 오탐 804명
- lgbm · logreg 결과가 들어오면 `compare.py` → `final.py` 다시 실행해 최종 모델 재선정
- 상세: [results/sample_set/SUMMARY.md](results/sample_set/SUMMARY.md)

</details>

<details>
<summary><b>결과 폴더</b> — <code>results/{데이터}/</code></summary>

<br>

| 경로 | 내용 | git |
|---|---|---|
| `SUMMARY.md` | 전체 요약 (compare · final 실행 시 자동 갱신) | O |
| `1_scores/*.json` | 실험별 점수 · 파라미터 | O |
| `2_compare_*` | 전체 실험표 · 모델별 후보 | O (예준) |
| `3_final/` | 최종 모델 test 점수 · 혼동행렬 · PR 곡선 · 앱용 정의 | O (예준) |
| `4_figures/` · `5_errors/` | SHAP 그림 · 오분류 분석 | O |
| `_models/` · `_preds/` | 모델 파일 · 예측 확률 | xgb·rf만 O, 이후 실험은 드라이브 |

</details>

---

## 🖥️ Streamlit 앱

<details>
<summary><b>메뉴 5개</b> — 현황 파악 → 위험 회원 → 원인 → 리텐션 실행</summary>

<br>

| 메뉴 | 페이지 | 답하는 질문 | 파일 |
|---|---|---|---|
| 01 이탈 현황 | 이탈 현황 | 지금 전체 이탈 상황과 위험 규모는? | `views/dashboard.py` |
| 02 위험 회원 관리 | 위험 회원 목록 · 회원 상세 진단 | 누가, 왜 위험한가? (What-if 재예측) | `views/risk_list.py` · `diagnose.py` |
| 03 원인 · 패턴 분석 | 이탈 패턴 분석 | 어떤 행동·결제 패턴에서 이탈이 많은가? | `views/patterns.py` |
| 04 리텐션 전략 · 캠페인 | 리텐션 액션 · 캠페인 예산 | 누구에게 어떤 메시지를, 몇 명까지? | `views/action.py` · `campaign.py` |
| 05 모델 관리 (관리자) | 모델 성능 비교 | 이 예측을 얼마나 믿을 수 있나? | `views/models.py` |

</details>

<details>
<summary><b>숫자의 근거 · 위험 등급</b></summary>

<br>

| 구분 | 의미 | 예 |
|---|---|---|
| 실측 | 데이터 정답 그대로 | 전체 이탈률, 패턴별 이탈률 |
| 예측 | 최종 모델의 test 회원 이탈 확률 | 위험 등급, 회원별 확률 |
| 해석 | SHAP: 확률을 올리고 내린 요인 (%p) | 주요 원인, 영향 변수 TOP |
| 가정 | 사람이 정한 값 | 1인당 비용, 회복률, 예상 순이익 |

| 등급 | 기준 |
|---|---|
| 고위험 | 이탈 확률 ≥ OOF Recall 0.6 지점 |
| 중위험 | ≥ 최종 임계값 (OOF Recall 0.8 지점) |
| 저위험 | 그 아래 (별도 대응 없음) |

</details>

<details>
<summary><b>앱 파일 · 연결</b></summary>

<br>

| 파일 | 역할 |
|---|---|
| `app/app.py` | 메뉴 · 공통 틀 · 사이드바 데이터 선택 |
| `app/core.py` | 데이터 · SHAP · 변수 표시 이름(`LABEL`) · 원인 묶음(`CAUSE`) · 대책(`ACTION`) |
| `app/predict.py` | 최종 모델 불러와 예측 |
| `app/ai_message.py` | 리텐션 메시지 생성 · 점검 · 발송 기록 (Claude API 있으면 사용, 없으면 규칙 템플릿) |

| 앱이 읽는 것 | 경로 | 만드는 명령 |
|---|---|---|
| 최종 모델 · 임계값 | `results/{데이터}/3_final/` + `_models/` | `analysis/final.py` |
| 예측 확률 | `results/{데이터}/_preds/` | `models/{모델}.py` |
| 모델 비교표 | `results/{데이터}/2_compare_*.csv` | `analysis/compare.py` |

- 발송은 CRM 미연동 → `send_log.json`에 기록만 저장 (git 제외)
- 페이지별 상세: [docs/APP_GUIDE.md](docs/APP_GUIDE.md)

</details>

---

## 🤝 GitHub 규칙

<details>
<summary><b>브랜치 · PR</b></summary>

<br>

```bash
git pull origin main                      # 작업 전 최신화
git checkout -b feature/lgbm              # 내 브랜치 (feature/logreg, feature/app ...)
git add models/lgbm.py experiments/lgbm/  # 내 파일만 골라서 (git add . 금지)
git commit -m "lgbm: 튜닝 + 변수 제외 실험"
git push -u origin feature/lgbm           # → GitHub에서 Pull Request → 예준 확인 후 병합
```

- `main` 직접 push 금지 · `SUMMARY.md` · `2_compare_*` · `3_final/`은 예준만 커밋
- `data/`, `_models/`, `_preds/`는 자동 제외 → 드라이브 공유

</details>
