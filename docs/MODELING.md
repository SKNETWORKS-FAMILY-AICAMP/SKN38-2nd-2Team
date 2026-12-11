# 모델링 가이드 — 모델 담당자용

> **각자 자기 파일·폴더에서 자유롭게 실험하면 됩니다. 결과는 공통 규칙으로 자동 저장되고, 예준이 모아서 같은 기준으로 비교합니다.**
> 남의 파일을 고칠 일이 없어서 GitHub 충돌도 나지 않습니다.

## 1. 담당
| 모델 | 담당 | 내 파일 | 내 실험 폴더 |
|---|---|---|---|
| 로지스틱 회귀 | 기현 | `models/logreg.py` | `experiments/logreg/` |
| LightGBM | 지훈 | `models/lgbm.py` | `experiments/lgbm/` |
| XGBoost · 랜덤 포레스트 | 예준 | `models/xgb.py`, `models/rf.py` | `experiments/xgb/`, `experiments/rf/` |
| 통합 (비교·앙상블·최종) | 예준 | `analysis/compare.py`, `final.py`, `notebooks/integration.ipynb` | |
| CatBoost (선택) | 여유 있는 사람 | `models/lgbm.py`를 복사해 `catboost.py`로 만들기 | `experiments/catboost/` |

## 2. 공통 조건 (코드가 자동으로 지킴, 바꾸지 않음)
| 항목 | 기준 | 위치 |
|---|---|---|
| 데이터 | 같은 변수 파일 (`data/sample_set.csv`, 10만 명) | `common/config.py` |
| 타깃 | `is_churn` (이탈 = 1) | |
| 분할 | train/test 고정 파일 (`data/{파일명}_split.csv`) | `common/data.py` |
| CV | 5-fold StratifiedKFold, `random_state=42`, 회원 ID 순 정렬 → **전원 같은 fold** | |
| 튜닝 | Optuna, CV **PR-AUC 최대화**, 기본 30회 (`TUNE_METRIC="log_loss"`로 Kaggle 기준 전환 가능) | |
| 임계값 | **OOF**에서 Recall ≥ 0.80을 만족하는 가장 높은 값 | `common/evaluate.py` |
| 지표 | 표시 순서: **log_loss**(Kaggle 공식·외부 비교) → **pr_auc**(선정 기준) → recall · precision · f1(임계값 적용 = 운영 성능) → roc_auc · accuracy(참고) | `experiments/xgb/metric_rationale.md` |
| test | 튜닝·임계값에 사용 금지. 최종 1개만 `final.py`에서 공개 | |
| 전처리 | `make_model` 안의 Pipeline으로 → fold마다 train 부분에만 fit (누수 없음) | 각자 모델 파일 |

**고정되는 것은 실험 환경과 채점 방식뿐입니다.** 전처리, 파라미터, 사용할 변수는 모델마다 자유입니다.

## 3. 고칠 수 있는 것 / 없는 것
| 구분 | 파일 | |
|---|---|---|
| ✅ 자유 | `models/{내 모델}.py`의 `수정 영역` (NAME 제외) | DROP, BASE, space, make_model |
| ✅ 자유 | `experiments/{내 모델}/` 안 전부 | 노트북, 메모, 보고서, 추가 스크립트 |
| ❌ 수정 금지 | `common/`, `analysis/`, 다른 사람 모델 파일 | 바꿔야 하면 예준에게 요청 |
| ❌ 금지 | 새 변수 만들기, 데이터 행 제거·재샘플링 | 근거와 함께 팀에 제안 → 채택되면 **새 데이터 버전으로 전원 다시 실행** |

## 4. 실험하는 법
터미널과 노트북 중 편한 쪽을 쓰면 되고, **결과는 같은 곳에 같은 형식으로 저장**됩니다.

**터미널**
```bash
python models/lgbm.py --no-tune                      # 기본 → lgbm_base
python models/lgbm.py                                # 튜닝 → lgbm_tuned (실데이터 15~30분)
# 수정 영역을 고친 뒤
python models/lgbm.py --no-tune --tag v2 --note "잎 15, 양성가중 5"   # → lgbm_v2
```
옵션: `--dry` (2만 명·3회 리허설, 결과는 `_dry`로 따로 저장) / `--data 다른파일.csv` / `--n-trials 50`

**노트북** `experiments/{내 모델}/{내 모델}.ipynb`
- 셀 순서: 기본 → 튜닝 → 자유 실험 → 내 실험 비교 → 중요도·SHAP·오분류 → 확정
- 자유 실험 셀에서는 파일을 고치지 않고 바로 바꿔 볼 수 있습니다.
```python
run(M.NAME, M.make_model, {**M.BASE, "num_leaves": 15}, dry=DRY, tag="nl15", note="잎 15")   # 파라미터
run(M.NAME, M.make_model, M.BASE, dry=DRY, drop=["tx_cnt"], tag="no_txcnt", note="tx_cnt 제외")  # 변수 제외
run(M.NAME, my_make_model, M.BASE, dry=DRY, tag="l1", note="L1 규제")                        # 전처리·모델 구조
```
- **실험마다 `tag`를 다르게** 주세요. 같은 tag로 다시 돌리면 이전 결과를 덮어씁니다.
- 직접 만든 전처리 함수는 노트북이 아니라 `models/{내 모델}.py`에 정의하세요. 그래야 저장된 모델을 다른 사람이 불러올 수 있습니다.

**확정 단계:** 가장 좋은 설정을 `models/{내 모델}.py`의 수정 영역으로 옮긴 뒤 아래를 실행하세요. 누구든 같은 파일로 같은 결과를 재현할 수 있어야 합니다.
```bash
python models/{내 모델}.py --no-tune --tag best --note "확정 설정 요약"
```

## 5. 분석 도구 (누구나 자기 실험으로 실행)
| 명령 | 결과 | 보는 법 |
|---|---|---|
| `python analysis/shap_report.py --model lgbm_best` | `4_figures/shap_*` | 중요도 TOP10, 방향 (값↑ → 이탈↑/↓, 비단조면 그림 확인) |
| `python analysis/errors.py --model lgbm_best` | `5_errors/errors_*` | `fn_vs_tp_auc`가 0.5에서 멀수록, 그 변수에서 놓친 이탈자와 잡은 이탈자가 갈림 / `errors_group_*` = 범주별 놓친 비율 |
| `python analysis/compare.py` | 화면 출력 | 팀 전체에서 내 모델의 위치 (**커밋하지 않기**) |
| 로지스틱 회귀 계수 | 노트북 5번 셀 | 표준화 후 계수라 변수끼리 크기 비교 가능 |

## 6. 제출 (산출물)
1. **코드**: `models/{내 모델}.py` (확정 설정 반영)
2. **점수**: `results/sample_set/1_scores/{내 모델}_*.json` (기본·튜닝·추가 실험 전부)
3. **해석**: `4_figures/*_{내 모델}_best*`, `5_errors/*_{내 모델}_best*`
4. **보고서**: `experiments/{내 모델}/report.md` (`experiments/report_template.md` 복사)
   - 실험별 성능 비교표, 최적 파라미터
   - 중요 변수와 해석
   - FN/FP 분석
   - 발견한 데이터 문제 (이상치·결측·불균형)와 개선 아이디어
5. **드라이브**: 후보 실험(`_best` 등)의 `_preds/{이름}_oof·test.parquet`, `_models/{이름}.pkl` 업로드 → 앙상블·최종에 사용

## 7. GitHub
```bash
git checkout -b feature/lgbm                    # 처음 한 번 (feature/logistic, feature/xgboost ...)
git add models/lgbm.py experiments/lgbm/ results/sample_set/1_scores/lgbm_* \
        results/sample_set/4_figures/*lgbm_* results/sample_set/5_errors/*lgbm_*
git commit -m "lgbm: 튜닝 + 변수 제외 실험"
git push -u origin feature/lgbm                 # GitHub에서 Pull Request → 예준 확인 후 병합
```
- `git add .`는 쓰지 마세요. 내 파일만 골라서 add 합니다.
- `SUMMARY.md`, `2_compare_*`, `3_final/`은 예준만 커밋합니다 (통합 결과).
- `data/`, `_preds/`, `_models/`는 git에서 자동 제외되므로 드라이브로 공유하세요.
- 작업 전 `git pull origin main`으로 최신 코드를 받으세요.

## 7-1. Claude / ChatGPT에게 코드를 맡길 때 붙일 문구
```
이 저장소는 팀 공통 실험 규칙이 코드로 고정돼 있다 (docs/MODELING.md 참고).
나는 [모델명] 담당이고 models/[파일].py 의 '수정 영역'과 experiments/[폴더]/ 만 수정한다.
common/, analysis/, 다른 모델 파일은 수정하지 않는다.
실험은 common.train.run(...)으로 실행하고, 전처리는 make_model 안 Pipeline으로 넣는다.
test 데이터로 튜닝·임계값을 정하지 않는다. 새 변수를 만들지 않는다.
```

## 8. 결과 json 읽는 법 (`1_scores/{이름}.json`)
| 키 | 의미 |
|---|---|
| `oof` | **비교 기준** 점수 (train 5-fold, 임계값 적용) |
| `oof_pr_auc_fold_std` | fold 간 흔들림. 차이가 이것보다 작으면 동률 |
| `test` | 저장만 하고 최종 단계 전에는 보지 않기 |
| `threshold` | OOF에서 정한 임계값 |
| `params`, `dropped`, `columns`, `note` | 재현 정보 (파라미터, 제외 변수, 사용 변수, 설명) |
| `tune_metric`, `base_cv`, `tune_cv` | 튜닝 기준, BASE 점수 → 최고 점수 |

## 9. 비교·최종 규칙 (예준이 실행)
1. **후보**: 모델 종류별로 OOF PR-AUC가 가장 높은 실험 1개 (실험을 많이 해도 종류당 1개)
2. **동률**: 1등과의 차이가 1등의 fold 표준편차 이하이면 log_loss·속도·해석력으로 판단
3. **앙상블**: 상위 2개를 OOF로 가중평균하고, 단독보다 PR-AUC가 +0.01 이상일 때만 채택
4. **최종**: test를 처음이자 한 번만 공개 → 앱 (`app/`)
