# 모델링 가이드

모든 모델은 같은 데이터 · 분할 · 검증 · 채점 규칙으로 학습되고, 결과는 같은 형식으로 저장되어 자동 비교됨.

## 1. 구성
| 구분 | 파일 | 역할 |
|---|---|---|
| 모델 정의 | `models/{logreg, rf, xgb, lgbm, cat}.py` | 모델 이름 · 기본 하이퍼파라미터 · 탐색 범위 · 파이프라인 |
| 공통 학습 | `common/train.py` | 튜닝 → 5-fold OOF → 임계값 → 전체 학습 → test 채점 → 저장 |
| 공통 설정 | `common/config.py` | 데이터 · 평가 기준 · 결과 폴더 |
| 실험 노트북 | `experiments/{모델}/` | 베이스 모델 · 튜닝 모델 · 하이퍼파라미터 테스트 · 해석 |
| 비교 · 선정 | `analysis/compare.py` → `analysis/final.py` | 후보 선정 · 앙상블 판단 · 최종 모델 test 채점 |

## 2. 공통 조건
| 항목 | 기준 |
|---|---|
| 데이터 | `data/train_set.csv` · 10만 명 · 22개 변수 · 기준일 2017-01-31 |
| 분할 | train 70% · test 30% 층화 고정 분할 (`data/train_set_split.csv`) |
| 검증 | StratifiedKFold 5-fold · `random_state=42` · 전 모델 동일 fold |
| 튜닝 | Optuna 30회 · CV PR-AUC 최대화 |
| 임계값 | OOF Recall ≥ 0.75를 만족하는 최대 임계값 |
| 지표 | Log Loss → PR-AUC → Recall · Precision · F1 → ROC-AUC · Accuracy |
| test | 튜닝 · 임계값 결정에 사용하지 않음 · 최종 모델만 채점 |
| 전처리 | 모델 파이프라인 안에서 fold별 train 부분에만 fit |

- 지표 · 임계값 근거: [reports/metric_rationale.md](../reports/metric_rationale.md)

## 3. 모델 파일 구조
| 항목 | 정의 |
|---|---|
| `NAME` | 모델 이름 → 실험 이름 `{NAME}_{tag}` (base · tuned) |
| `DROP` | 학습에서 제외할 변수 목록 |
| `BASE` | 기본 하이퍼파라미터 (튜닝 trial 0) |
| `space(t)` | Optuna 탐색 범위 |
| `make_model(p)` | 전처리 + 모델 파이프라인 |

## 4. 실행
```bash
python models/cat.py --no-tune    # 베이스 모델 → catboost_base
python models/cat.py              # 튜닝 모델 → catboost_tuned
```
| 옵션 | 기능 |
|---|---|
| `--tag` · `--note` | 실험 이름 · 설명 |
| `--n-trials` | 튜닝 횟수 |
| `--data` | 변수 파일 |
| `--dry` | 리허설 (2만 명 · 결과는 `_dry`로 분리, 비교 제외) |

## 5. 분석 도구
| 명령 | 출력 | 내용 |
|---|---|---|
| `python analysis/check_data.py` | `0_data_check.csv` | 결측 · 이상치 · 누수 점검 |
| `python analysis/compare.py` | `2_compare_*` | 전체 실험표 · 후보 · 앙상블 판단 |
| `python analysis/final.py` | `3_final/` | 최종 모델 test 채점 |
| `python analysis/shap_report.py --model {실험}` | `4_figures/` | SHAP 중요도 · 방향 |
| `python analysis/errors.py --model {실험}` | `5_errors/` | FN · FP 그룹별 변수 비교 |
| `python analysis/kaggle_submit.py --model {실험}` | `kaggle/` | Kaggle 제출 파일 |

## 6. 결과 파일 (`results/train_set/1_scores/{실험}.json`)
| 키 | 정의 |
|---|---|
| `oof` | 비교 기준 점수 (train 5-fold OOF, 임계값 적용) |
| `oof_pr_auc_fold_std` | fold 간 PR-AUC 표준편차 (동률 판단 기준) |
| `test` | test 점수 (최종 모델 선정 후에만 사용) |
| `threshold` | OOF로 정한 임계값 |
| `params` · `columns` · `features` | 하이퍼파라미터 · 사용 변수 · 데이터 버전 (재현 정보) |

## 7. 선정 규칙
1. **후보**: 모델별 OOF PR-AUC 최고 실험 1개
2. **동률**: 1위와 차이 ≤ 1위 fold 표준편차 → Log Loss · 속도 · 해석으로 결정
3. **앙상블**: 상위 2개 OOF 가중평균이 단독보다 PR-AUC +0.01 이상일 때 채택
4. **최종**: test 1회 채점 → 앱 · Kaggle 제출
