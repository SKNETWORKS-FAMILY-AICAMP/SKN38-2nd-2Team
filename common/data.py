"""데이터 로드 · 분할 · 검수

load_data(dry) → X_train, X_test, y_train, y_test
- 분할 우선순위: split_ids.csv → 변수 파일의 set 열 → data/{파일명}_split.csv → 층화 분할 생성
- 정렬: ID 순 (전 모델 동일 fold)
- 제외: 숫자 아닌 열 · 상수 열 · 중복 열 / LEAK_COLS 포함 시 중단
"""
import hashlib
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import config as C


def ensure_feature_file() -> Path:
    f = Path(C.FEATURE_FILE)
    if f.exists():
        return f
    f.parent.mkdir(parents=True, exist_ok=True)
    data_url = os.getenv("DATA_URL")
    if not data_url:
        try:
            import streamlit as st
            data_url = st.secrets.get("DATA_URL")
        except Exception:
            data_url = None
    if data_url:
        import gdown
        # URL에 'id='가 있으면 ID만 추출, 아니면 전체 문자열을 ID로 사용
        file_id = data_url.split("id=")[-1].split("&")[0].strip() if "id=" in data_url else data_url.strip()
        gdown.download(id=file_id, output=str(f), quiet=True)
    return f


def feature_version():
    f = ensure_feature_file()
    return f"{f.stem}@{hashlib.md5(f.read_bytes()).hexdigest()[:8]}"


def read_features():
    f = ensure_feature_file()
    df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
    if C.ID_COL in df:
        df = df.set_index(C.ID_COL)
    elif df.columns[0].startswith("Unnamed"):
        df = df.set_index(df.columns[0])  # 저장 시 들어간 행 번호
        print(f"[주의] {C.ID_COL} 없음 → 행 번호를 ID로 사용 (다른 파일과 회원 연결 불가)")
    df.index = df.index.astype(str)
    df.index.name = C.ID_COL
    assert df.index.is_unique, "ID 중복"
    return df


def get_split(df, y):
    own = C.DATA_DIR / f"{C.FEATURE_FILE.stem}_split.csv"
    for path in (C.SPLIT_FILE, None, own):
        if path is None and C.SPLIT_COL in df:
            return df.pop(C.SPLIT_COL)
        if path is not None and path.exists():
            s = pd.read_csv(path, dtype={C.ID_COL: str}).set_index(C.ID_COL)[C.SPLIT_COL]
            if y.index.isin(s.index).all():
                return s
    tr, te = train_test_split(y.index.to_numpy(), test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE)
    s = pd.Series(["train"] * len(tr) + ["test"] * len(te), index=pd.Index(list(tr) + list(te), name=C.ID_COL), name=C.SPLIT_COL)
    s.to_csv(own)
    print(f"[split] {own.name} 생성 (층화 {1 - C.TEST_SIZE:.0%}/{C.TEST_SIZE:.0%})")
    return s


def load_data(dry=False, verbose=True):
    df = read_features()
    y = df.pop(C.TARGET).astype(int)
    split = get_split(df, y)
    df = df.drop(columns=C.SPLIT_COL, errors="ignore")

    ids = {s: sorted(split.index[split == s].intersection(df.index)) for s in ("train", "test")}
    if dry:
        for s, n in (("train", C.DRY_N * (1 - C.TEST_SIZE)), ("test", C.DRY_N * C.TEST_SIZE)):
            ys = y.loc[ids[s]]
            ids[s] = sorted(ys.groupby(ys, group_keys=False).sample(frac=min(1, n / len(ys)), random_state=C.RANDOM_STATE).index)
    X_tr, X_te, y_tr, y_te = df.loc[ids["train"]], df.loc[ids["test"]], y.loc[ids["train"]], y.loc[ids["test"]]

    assert not set(ids["train"]) & set(ids["test"]), "train·test 겹침"
    assert not [c for c in C.LEAK_COLS if c in X_tr], "누수 변수 존재"
    h = pd.Series({c: pd.util.hash_pandas_object(X_tr[c], index=False).sum() for c in X_tr})
    drop = sorted(set(X_tr.columns.difference(X_tr.select_dtypes("number").columns))
                  | {c for c in X_tr if X_tr[c].nunique(dropna=False) <= 1} | set(h.index[h.duplicated()]))
    X_tr, X_te = X_tr.drop(columns=drop), X_te.drop(columns=drop)
    if verbose:
        print(f"[{C.FEATURE_FILE.name}] train {X_tr.shape} 이탈 {y_tr.mean():.3f} | test {X_te.shape} 이탈 {y_te.mean():.3f}"
              f" | 제외 열 {drop or '-'}")
    return X_tr, X_te, y_tr, y_te


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def cat_cols(X):
    return [c for c in X.columns if c in C.CAT_COLS]


def num_cols(X):
    return [c for c in X.columns if c not in C.CAT_COLS]


def cats_to_int(X):
    """범주 코드(1.0 등 실수)를 정수로 — CatBoost 범주 지정용 (결측은 -1)"""
    X = X.copy()
    for c in cat_cols(X):
        X[c] = X[c].fillna(-1).astype(int)
    return X