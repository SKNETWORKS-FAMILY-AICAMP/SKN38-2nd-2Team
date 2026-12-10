python -m streamlit run app.py --server.port 8502

# KKBox 고객 이탈 예측 · 리텐션 대시보드

KKBox 음원 구독 회원이 **멤버십 만료 후 30일 안에 재구독하지 않을 가능성**을 예측합니다. Streamlit 대시보드에서 이탈 위험이 높은 회원을 찾고, 결제·청취 패턴을 바탕으로 리텐션 캠페인의 대상과 예산을 검토할 수 있습니다.

| 학습 데이터 | 최종 모델 | 테스트 성능 |
|---|---|---|
| 회원 100,000명 · 입력 변수 22개 · 이탈률 6.6% | XGBoost (`xgb_base`) | PR-AUC **0.828** · 재현율 **81.3%** · 정밀도 **66.7%** |

## 빠른 시작

### 1. 저장소 받기

```bash
git clone https://github.com/SKNETWORKS-FAMILY-AICAMP/SKN38-2nd-2Team.git
cd SKN38-2nd-2Team
```

이미 내려받았다면 저장소 폴더에서 다음 단계부터 시작합니다.

### 2. 가상 환경과 패키지 설치

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 3. 데이터 준비

팀 공유 드라이브의 `sample_set.csv`를 저장소의 `data/sample_set.csv`에 둡니다. 학습·테스트 분할 파일인 `data/sample_set_split.csv`는 처음 필요할 때 자동으로 생성됩니다.

### 4. 대시보드 실행

저장소에 포함된 최종 모델과 예측 결과를 사용하므로, 데이터를 준비하면 바로 실행할 수 있습니다. 터미널에 표시된 주소를 브라우저에서 엽니다.

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

```bash
# macOS / Linux
.venv/bin/python -m streamlit run app/app.py
```

## 대시보드에서 할 수 있는 일

| 메뉴 | 확인할 내용 |
|---|---|
| 이탈 현황 | 전체 이탈률과 위험 등급별 회원 규모를 확인합니다. |
| 위험 회원 관리 | 위험 회원을 찾아 상세 진단을 보고, 입력값을 바꿨을 때 예측이 어떻게 달라지는지 확인합니다. |
| 원인 · 패턴 분석 | 결제·청취 패턴별 실제 이탈률과 모델의 주요 예측 요인을 살펴봅니다. |
| 리텐션 전략 · 캠페인 | 회원별 대응과 메시지 초안을 확인하고, 예산에 맞춰 캠페인 대상을 검토합니다. |
| 모델 관리 | 모델별 성능과 최종 모델의 평가 결과를 확인합니다. |

이탈률은 실제 이탈 여부를 집계한 값입니다. 위험 등급은 모델이 예측한 이탈 확률로 정하며, SHAP은 각 변수가 예측에 기여한 방향과 크기를 보여 줍니다. 캠페인의 예상 손익은 비용과 회복률 가정에 따라 달라집니다. 발송을 확정하면 요청이 `send_log.json`에 기록됩니다. 실제 메시지 전송에는 CRM 연동이 필요합니다.

고위험 기준은 OOF 재현율 60%에 해당하는 확률입니다. 최종 임계값(약 0.237) 이상이면서 고위험 기준 미만이면 중위험, 최종 임계값 미만이면 저위험입니다.

화면별 사용법은 [앱 가이드](docs/APP_GUIDE.md)에서 확인할 수 있습니다.

## 데이터 구성

Kaggle의 **WSDM KKBox Churn Prediction** 데이터에서 회원 ID(`msno`)를 기준으로 네 테이블을 연결합니다.

| 원본 테이블 | 활용 |
|---|---|
| `train.csv` | 회원별 실제 이탈 여부(`is_churn`) |
| `transactions.csv` | 결제·갱신 이력에서 자동갱신, 거래 횟수, 해지 비율, 요금제 특성 생성 |
| `members_v3.csv` | 가입일, 가입 경로, 도시 정보 활용 |
| `user_logs.csv` | 일별 청취 기록에서 최근 청취량, 마지막 청취 이후 경과일, 재생 습관 계산 |

[변수 생성 코드](data/data_load.py)는 2017년 2월 28일까지의 거래·청취 기록을 사용합니다. 가입 기간은 2017년 3월 1일을 기준으로 계산합니다. [표본 추출 코드](data/Sampling.py)로 뽑은 100,000명 중 6,597명이 이탈했습니다. 이탈 비율을 유지하는 층화 분할로 학습 70,000명과 테스트 30,000명을 나눕니다(`random_state=42`).

| 변수 그룹 | 주요 변수와 읽는 법 |
|---|---|
| 결제·갱신 | `last_ok_renew`는 마지막 거래에서 자동갱신이 켜져 있고 해지 거래가 아닌지를 나타냅니다. `tx_cnt`는 전체 거래 횟수, `cancel_ratio`는 해지 거래 비율입니다. |
| 청취량 | `secs_7d_*`, `secs_14d_*`, `secs_30d_*`는 기간별 청취 시간 합계와 청취한 날의 평균입니다. `secs_trend_14d`는 최근 14일과 직전 14일의 청취량 차이입니다. |
| 청취 습관 | `days_since_last_log`는 마지막 청취 이후 경과일입니다. 기록이 없는 회원도 이 값이 0이므로 `total_day`가 0인지 함께 확인합니다. `monthly_total_sec_mean`은 청취한 날의 일평균 청취 시간입니다. |
| 가입 정보 | `tenure_days`는 가입 후 경과일, `registered_via`는 가입 경로, `city`는 도시 코드입니다. |

## 모델 평가와 결과

모든 모델에 같은 학습·테스트 분할과 5겹 층화 교차검증을 적용합니다. 각 학습 행을 해당 행이 검증에 포함된 폴드에서 예측한 값이 **OOF(Out-of-Fold) 예측**입니다. 모델 비교에는 OOF PR-AUC를 사용하고, 분류 임계값은 OOF 재현율이 80% 이상인 범위에서 가장 높은 값으로 선택합니다. 테스트 세트는 최종 성능 확인에 사용합니다.

| 비교 모델 | OOF PR-AUC | OOF 로그 손실 | 학습 시간 |
|---|---:|---:|---:|
| **XGBoost (`xgb_base`)** | **0.829** | **0.084** | **6.0초** |
| 랜덤 포레스트 (`rf_base`) | 0.827 | 0.086 | 9.7초 |

두 모델의 OOF PR-AUC 차이는 폴드 간 성능 변동 범위에 있었습니다. 로그 손실이 더 낮고 학습이 더 빠른 XGBoost를 최종 모델로 선정했습니다. 두 모델을 결합했을 때의 PR-AUC 개선 폭은 약 0.004로, 채택 기준인 0.01에 미치지 못했습니다.

임계값 **0.237**에서 테스트 회원 30,000명 중 실제 이탈자 1,979명을 평가했습니다. **1,608명을 탐지했고 371명을 놓쳤으며**, 재구독한 회원 804명을 이탈로 예측했습니다.

모델별 점수와 혼동행렬은 [결과 요약](results/sample_set/SUMMARY.md)에서, 학습·튜닝·해석·캐글 제출 명령은 [모델링 가이드](docs/MODELING.md)에서 확인할 수 있습니다. 가상 환경을 활성화한 뒤 아래 명령으로 XGBoost 학습이 정상 동작하는지 확인할 수 있습니다.

```bash
python models/xgb.py --no-tune --dry
```

## 저장소 구조

| 경로 | 내용 |
|---|---|
| [`app/`](app/) | Streamlit 대시보드, 모델 예측, 리텐션 메시지 |
| [`data/`](data/) | 원본 데이터의 변수 생성과 표본 추출 코드 |
| [`common/`](common/) · [`models/`](models/) | 공통 학습·평가 절차와 모델별 정의 |
| [`analysis/`](analysis/) · [`notebooks/`](notebooks/) | 데이터 점검, 모델 비교, 최종 평가, SHAP·오분류 분석 |
| [`experiments/`](experiments/) | 모델별 실험 자료와 보고서 양식 |
| [`results/sample_set/`](results/sample_set/) | 실험 점수, 비교표, 최종 평가, 앱에서 읽는 모델과 예측값 |
| [`docs/`](docs/) | 모델링 및 앱 가이드 |

## 팀과 협업

<details>
<summary>담당 업무와 브랜치</summary>

| 이름 | 담당 업무 | 브랜치 |
|---|---|---|
| 김예준 | PM, PR 검토·병합, XGBoost·랜덤 포레스트 모델링, 최종 모델 선정 | `feature/xgb`, `feature/rf` |
| 한기현 | 로지스틱 회귀 모델링, 인공지능 학습 결과서 | `feature/logreg` |
| 노지훈 | 데이터 수집·전처리·EDA 주 담당, LightGBM 모델링 | `feature/data`, `feature/lgbm` |
| 이현지 | 전처리·EDA 지원, 인공지능 데이터 전처리 결과서 | `feature/data` |
| 이승화 | Streamlit 화면 설계·개발, 발표 자료 구성 | `feature/app` |

</details>

<details>
<summary>작업 시작부터 PR 병합까지</summary>

1. 담당 브랜치로 이동하고 `git pull origin main`으로 최신 변경 사항을 반영합니다.
2. `git add 수정한파일경로`로 필요한 파일만 선택하고 `git status`로 커밋 대상을 확인합니다.
3. `git commit -m "업무: 작업 내용"`으로 기록합니다. 푸시 전에 커밋 메시지와 변경 파일 목록을 디스코드에 공유한 뒤 `git push`를 실행합니다.
4. GitHub에서 담당 브랜치를 비교 브랜치로, `main`을 대상 브랜치로 설정해 PR을 엽니다. PM 검토와 병합 공지가 끝나면 각자 작업 브랜치에 최신 `main`을 반영합니다.

- `main`은 PR로만 변경합니다. `common/`, `analysis/`, 다른 담당자의 모델 파일을 변경해야 하면 PM에게 요청합니다.
- 데이터 변경은 `feature/data`에서 진행하고 공유 드라이브 업데이트와 함께 팀에 알립니다. `data/`의 데이터 파일은 공유 드라이브에서 관리합니다.
- `SUMMARY.md`, `2_compare_*`, `3_final/` 및 앱에서 공용으로 사용하는 모델·예측 파일은 PM이 반영합니다. 개인 실험 모델과 예측은 로컬에 보관하고, 비교 후보는 공유 드라이브에 올립니다.

</details>
