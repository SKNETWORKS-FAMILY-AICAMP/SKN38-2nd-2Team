# 누수 수정 전 결과 기록 (sample_set · 기준일 2017-02-28)

기준일을 2017-02-28로 잡아 정답 정보가 변수에 섞였던 시기의 결과. **기록 보관용이며 앱 · 학습 · 비교에는 쓰지 않음.**

## 정의
- **sample_set**: 기준일 2017-02-28로 만든 변수 파일 (원본 `data/archive/sample_set.csv`, git 제외)
- **누수 원인**: 2월 만료 회원의 정답 판정 기간(만료 후 30일)과 변수 집계 기간이 겹침 → 2월 중 재결제 기록이 변수에 들어감
- **수정**: 기준일을 Kaggle 공식 historyCutoff인 2017-01-31로 변경 → `train_set.csv` · `results/train_set/`

## 수정 전후 비교
| 항목 | 수정 전 (여기) | 수정 후 (`results/train_set/`) |
|---|---|---|
| 최종 모델 | xgb_base | catboost_tuned |
| 내부 test PR-AUC | 0.83 | 0.53 |
| Kaggle Log Loss (Private) | 0.124 | 0.110 |

- 내부 점수는 낮아졌지만 Kaggle 점수는 좋아짐 = 수정 전 점수는 정답을 엿본 몫이 섞인 것
- 상세 근거: [reports/2_leak_check.ipynb](../../reports/2_leak_check.ipynb)

## 앱 · 학습에서 빠진 이유
- 앱은 `results/*/3_final`이 있는 폴더를 데이터 선택지로 보여줌 → `results/` 밖으로 옮겨 선택지에서 제외
- 모델 파일(`_models`) · 예측(`_preds`) · 제출 파일(`kaggle`)은 용량 문제로 git 제외 (로컬에만 존재)
