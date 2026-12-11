# GitHub 협업 규칙

> README에서 옮겨 온 팀 내부 작업 규칙 (브랜치 · 설치 · 매일 루틴 · PR · 파일 관리)

**핵심**: 내 브랜치에서 작업 → push → PR → PM 확인 후 `main` 병합 → 전원 최신 코드 동기화

<details>
<summary><b>브랜치 구성</b></summary>

<br>

| 브랜치 | 업무 | 담당 |
|---|---|---|
| `main` | 공통 기준 코드 · 최종 통합 | 직접 작업 X · PR 병합으로만 변경 |
| `feature/xgb` | XGBoost | 김예준 |
| `feature/rf` | 랜덤 포레스트 | 김예준 |
| `feature/logreg` | 로지스틱 회귀 · 학습 결과서 | 한기현 |
| `feature/lgbm` | LightGBM · CatBoost | 노지훈 |
| `feature/data` | 데이터 수집 · 전처리 · EDA | 노지훈 · 이현지 |
| `feature/app` | Streamlit 앱 | 이승화 |

- 새 업무 생기면 브랜치 추가 (한 사람이 여러 개 가능): `git checkout main && git pull && git checkout -b feature/작업명`

</details>

<details>
<summary><b>처음 한 번 설정</b> — 받기 → 설치 → 내 브랜치 → 데이터 → 실행 확인</summary>

<br>

**① 저장소 받기**

```bash
git clone https://github.com/SKNETWORKS-FAMILY-AICAMP/SKN38-2nd-2Team.git
cd SKN38-2nd-2Team
```
- 이미 폴더가 있으면 생략 → `git remote -v`로 연결만 확인

**② 패키지 설치** (처음 · 패키지 없을 때만)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # macOS xgboost 에러 시: brew install libomp
```

**③ 내 브랜치로 이동** (한 번 바꾸면 계속 유지)

```bash
git checkout feature/내브랜치        # 예: git checkout feature/lgbm
```

**④ 데이터 준비**
- 공유 드라이브 `train_set.csv` → `data/` 폴더에 저장
- 분할 파일 `train_set_split.csv`는 첫 실행 때 자동 생성 (누가 만들어도 동일)

**⑤ 실행 확인**

```bash
python models/xgb.py --no-tune --dry   # 리허설 학습 (에러 없으면 OK)
python -m streamlit run app/app.py     # 앱 실행 (python -m → 가상환경의 streamlit 사용, 아나콘다 충돌 방지)
```

</details>

<details>
<summary><b>매일 작업 루틴</b> — 시작 전 pull · 작업 후 push</summary>

<br>

**① 시작 전: 최신 코드 반영**

```bash
git branch                    # * 표시가 내 브랜치인지 확인 (VS Code 왼쪽 아래에도 보임)
git checkout feature/내브랜치   # 내 브랜치가 아닐 때만
git pull origin main          # main 최신 내용을 내 브랜치에 반영
```

**② 작업 후: 업로드**

```bash
git add 수정한파일경로          # 올릴 파일만 선택 (git add . 금지)
git status                    # 올라갈 파일 확인 (필수)
git commit -m "업무: 작업 내용"
git push
```

| 명령어 | 역할 |
|---|---|
| `git add` | 업로드할 파일 선택 |
| `git status` | 변경 파일 확인 |
| `git commit` | 변경 사항 기록 |
| `git push` | GitHub에 업로드 |

- 커밋 메시지: `업무: 작업 내용` (예: `lgbm: 튜닝 30회 + tx_cnt 제외 실험`)

</details>

<details>
<summary><b>PR · 병합</b></summary>

<br>

1. GitHub에서 **Compare & pull request** 클릭
2. 방향 확인: **`main` ← `feature/내브랜치`**
3. 변경 내용 작성 후 PR 생성
4. PM 확인 후 병합 → 디스코드 공지
5. 공지 후 전원 `git pull origin main`

</details>

<details>
<summary><b>규칙 · 파일 관리</b></summary>

<br>

**작업**
- `main` 직접 push 금지 → 본인 브랜치에서 작업 후 PR로 병합
- `common/`, `analysis/`, 다른 담당자 모델 파일 수정 금지 (변경 필요 시 PM에게 요청)
- `SUMMARY.md` · `2_compare_*` · `3_final/` 커밋은 PM만
- 데이터 변경은 `feature/data`에서만 → 팀 공지 + 공유 드라이브 업데이트

**파일 관리**

| 폴더 | 관리 |
|---|---|
| `data/` | GitHub 미업로드 · 드라이브 공유 |
| `_models/` | 최종 모델(`catboost_tuned`)만 GitHub (`git add -f`) · 개인 실험 모델은 개인 PC → 후보만 드라이브 |
| `_preds/` | 최종 모델 예측만 GitHub · 나머지는 개인 PC → 후보만 드라이브 |

</details>

<details>
<summary><b>변경 사항 공유 양식</b> — push 전 디스코드에 공유 후 push</summary>

<br>

```
- 커밋 메시지 (변경 사항 요약) :
- 변경될 파일 :
```

</details>
