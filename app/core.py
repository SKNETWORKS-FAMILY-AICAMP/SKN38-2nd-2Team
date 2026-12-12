"""앱 공통 모듈 (페이지는 app/views/)
get()        최종 모델·데이터·예측 확률 묶음 (results/{데이터}/3_final 기준, 캐시)
contrib()    회원별 SHAP → 이탈 확률 기여(%p)로 환산
reasons()    위험 회원별 가장 큰 이탈 원인 (목록·전략·메시지 공용)
LABEL·CAUSE·ACTION   변수 → 한글 이름 / 변수 → 원인 묶음 / 원인 → 대책
card·kpi·bar·donut   목업 스타일 HTML 조각
"""
import numpy as np
import pandas as pd
import streamlit as st
from app.predict import load as load_final
from common import config as C
from common.data import load_data
from common.evaluate import threshold_at_recall

# ── 색 ──  BRAND = KKBOX 공식 블루(#09CEF6, 로고·포인트만) / 채움색 = 막대·도넛 / 글자색 = 흰 배경 대비 4.5:1 이상 (WCAG AA)
BRAND, CYAN, CYAN_L, NAVY, RED, AMBER, GREEN, GRAY = "#09CEF6", "#139FD6", "#BDEBFA", "#10263B", "#EF4F6E", "#F5A524", "#1FA971", "#5F6F7E"
INK = "#0077A8"  # 강조 글자 (파랑)
INK_OF = {RED: "#C8294D", AMBER: "#9A5B00", GREEN: "#0F7A4C", CYAN: INK, BRAND: INK}


SOFT = {RED: "#FDEDF1", AMBER: "#FFF5E3", GREEN: "#E7F6EF", CYAN: "#E6F4FA"}    # 알림 연한 배경
BORDER = {RED: "#F7C3CE", AMBER: "#F6DBA8", GREEN: "#B5E2CD", CYAN: "#B8E3F4"}  # 알림 테두리


def ink(color):
    """채움색 → 같은 계열 글자색 (밝은 색 글자는 안 읽힘)"""
    return INK_OF.get(color, color)
HIGH_RECALL = 0.5  # 고위험 = OOF Recall 0.5 지점 이상, 정밀도 약 0.5 (중위험 = 최종 임계값, Recall 0.75)

# ── 변수 → (한글 이름, 표시 형식) ──  형식: h 시간(초→시간) / d 일 / p 비율 / b 켬·끔 / n 숫자
LABEL = {
    "last_listen_gap": ("마지막 청취 후 공백", "d"), "last_gap_per_plan": ("요금제 대비 청취 공백", "p"),
    "secs_7d": ("최근 7일 청취", "h"), "secs_14d": ("최근 14일 청취", "h"), "secs_prev": ("이전 14일 청취", "h"),
    "secs_all": ("30일 청취", "h"), "secs_trend": ("청취 추세", "h"),
    "days_7d": ("최근 7일 청취 일수", "d"), "days_14d": ("최근 14일 청취 일수", "d"), "days_prev": ("이전 14일 청취 일수", "d"),
    "days_all": ("30일 청취 일수", "d"), "full_ratio": ("끝까지 들은 비율", "p"),
    "unq_7d": ("최근 7일 곡 수", "n"), "unq_14d": ("최근 14일 곡 수", "n"), "unq_prev": ("이전 14일 곡 수", "n"), "unq_all": ("30일 곡 수", "n"),
    "n100_7d": ("최근 7일 완청 곡", "n"), "n100_14d": ("최근 14일 완청 곡", "n"), "n100_prev": ("이전 14일 완청 곡", "n"),
    "n100_all": ("30일 완청 곡", "n"), "nall_7d": ("최근 7일 재생", "n"), "nall_14d": ("최근 14일 재생", "n"),
    "nall_prev": ("이전 14일 재생", "n"), "nall_all": ("30일 재생", "n"),
    "last_auto_renew": ("자동갱신", "b"), "auto_renew_ratio": ("자동갱신 비율", "p"), "is_renew_auto": ("자동갱신", "b"),
    "cancel_cnt": ("해지 횟수", "n"), "last_is_cancel": ("최근 해지", "b"), "is_cancel": ("해지", "b"),
    "last_plan_days": ("요금제 기간", "d"), "plan_days_mean": ("평균 요금제 기간", "d"),
    "last_pay_method": ("결제수단", "n"), "last_paid": ("마지막 결제액", "n"), "discount_mean": ("평균 할인액", "n"),
    "is_discounted": ("할인 적용", "b"), "pay_discount_amount": ("할인액", "n"),
    "trx_cnt": ("결제·갱신 횟수", "n"), "tx_cnt": ("결제·갱신 횟수", "n"), "reg_days": ("가입 기간", "d"), "tenure_days": ("가입 기간", "d"),
    "registered_via": ("가입 경로", "n"), "city": ("도시", "n"), "age": ("나이", "n"), "gender": ("성별", "n"),
    "total_day": ("청취 일수", "d"), "monthly_total_sec_mean": ("월 평균 청취", "h"), "unique_mean": ("평균 곡 수", "n"),
    "ration_almost": ("거의 끝까지 들은 비율", "p"), "ratio_25": ("25% 미만 청취 비율", "p"),
    # 22개 변수 추가분
    "last_ok_renew": ("정상 갱신 (자동갱신·미해지)", "b"), "cancel_ratio": ("해지 비율", "p"), "daily_plan_price": ("하루 요금", "n"),
    "secs_7d_sum": ("최근 7일 청취", "h"), "secs_14d_sum": ("최근 14일 청취", "h"), "secs_30d_sum": ("최근 30일 청취", "h"),
    "secs_7d_mean": ("최근 7일 하루 평균 청취", "h"), "secs_14d_mean": ("최근 14일 하루 평균 청취", "h"),
    "secs_30d_mean": ("최근 30일 하루 평균 청취", "h"), "secs_trend_14d": ("청취 추세 (최근 14일 − 이전)", "h"),
    "days_since_last_log": ("마지막 청취 후 공백", "d"),
}

# ── 같은 의미의 열 (데이터 파일마다 이름이 다름 → 페이지는 core.col(X, *ROLE[역할])로 찾음) ──
ROLE = {"auto": ("last_auto_renew", "is_renew_auto", "last_ok_renew"), "gap": ("last_listen_gap", "days_since_last_log"),
        "cancel": ("cancel_cnt", "is_cancel", "cancel_ratio"), "plan": ("last_plan_days",), "tx": ("trx_cnt", "tx_cnt"),
        "trend": ("secs_trend", "secs_trend_14d"), "full": ("full_ratio", "ration_almost"), "listen14": ("secs_14d", "secs_14d_sum")}

# ── 변수 → 원인 묶음 ──
CAUSE = {**{c: "auto" for c in ("last_auto_renew", "auto_renew_ratio", "is_renew_auto", "last_ok_renew")},
         **{c: "gap" for c in ("last_listen_gap", "last_gap_per_plan", "days_since_last_log")},
         **{c: "cancel" for c in ("cancel_cnt", "last_is_cancel", "is_cancel", "cancel_ratio")},
         **{c: "plan" for c in ("last_plan_days", "plan_days_mean")},
         **{c: "pay" for c in ("last_pay_method",)},
         **{c: "price" for c in ("last_paid", "discount_mean", "is_discounted", "pay_discount_amount", "daily_plan_price")},
         **{c: "tenure" for c in ("trx_cnt", "tx_cnt", "reg_days", "tenure_days")}}
for _c, (_, _f) in LABEL.items():  # 나머지 청취 지표 = 청취량 감소
    if _c not in CAUSE and _c not in ("registered_via", "city", "age", "gender"):
        CAUSE[_c] = "drop"

# ── 원인 → (원인 이름, 대책, 시점, 채널, 비용) ──
ACTION = {
    "auto": ("자동갱신 꺼짐", "갱신 안내 + 자동갱신 전환 혜택", "만료 D-7", "앱 푸시", "낮음"),
    "gap": ("청취 공백", "취향 기반 추천 플레이리스트 + 복귀 알림", "즉시", "앱 푸시", "낮음"),
    "drop": ("청취량 감소", "추천 플레이리스트 · 신곡 알림", "즉시", "앱 내", "낮음"),
    "cancel": ("해지 이력", "해지 사유 설문 + 맞춤 요금제", "해지 직후", "이메일", "중간"),
    "plan": ("요금제 기간", "장기권 재구매 할인", "만료 D-14", "쿠폰", "높음"),
    "pay": ("결제수단 (수동 결제)", "자동결제 등록 안내", "만료 D-7", "앱 푸시", "낮음"),
    "price": ("결제 금액", "복귀 할인 1개월", "만료 D-3", "쿠폰", "높음"),
    "tenure": ("갱신 이력 적음", "단기 회원 온보딩 · 혜택 안내", "만료 D-7", "이메일", "낮음"),
    "etc": ("기타 (가입 정보)", "일반 리텐션 안내", "만료 D-7", "앱 푸시", "낮음"),
}


def label(c):
    return LABEL.get(c, (c, "n"))[0]


def fmt(c, v):
    if pd.isna(v):
        return "기록 없음"
    f = LABEL.get(c, (c, "n"))[1]
    return {"h": f"{v / 3600:.1f}시간", "d": f"{v:,.0f}일", "p": f"{v:.0%}",
            "b": "켬" if v >= 0.5 else "끔"}.get(f, f"{v:,.0f}" if abs(v) >= 10 else f"{v:.2f}".rstrip("0").rstrip("."))


def col(X, *names):
    """데이터에 있는 첫 번째 열 이름 (없으면 None)"""
    return next((n for n in names if n in X), None)


def short(msno):
    """회원 ID 줄임 (긴 msno만, 행 번호 ID는 그대로)"""
    s = str(msno)
    return s if len(s) <= 8 else s[:6] + "…"


# ── 데이터·모델 ──
def load_preds(name, kind):
    """_preds/{name}_{kind}.parquet (학습 라이브러리 없이 읽기)"""
    return pd.read_parquet(C.PRED_DIR / f"{name}_{kind}.parquet")["p"]


@st.cache_resource(show_spinner="모델·데이터 불러오는 중…")
def _load(data_name):
    C.use_data(data_name)
    final = load_final()
    X_tr, X_te, y_tr, _ = load_data(verbose=False)
    name = final["model"]
    p_oof = load_preds(name, "oof").loc[y_tr.index]
    main = max(final["components"], key=final["components"].get)  # 해석용 대표 모델 (앙상블이면 비중 큰 쪽)
    return {"final": final, "name": name, "main": main, "X_tr": X_tr, "X_te": X_te,
            "mid": final["threshold"], "high": threshold_at_recall(y_tr, p_oof, HIGH_RECALL),
            "data": C.FEATURE_FILE.name}


def datasets():
    """최종 모델이 있는 데이터 목록 (최근 만든 순)"""
    fins = sorted(C.ROOT.glob("results/*/3_final/final_model.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    names = {f.stem: f.name for f in C.DATA_DIR.iterdir() if f.suffix in (".csv", ".parquet") and not f.stem.endswith("_split")}
    return [names[f.parents[1].name] for f in fins if f.parents[1].name in names]


def get():
    """사이드바에서 고른 데이터(없으면 최근 최종 모델)의 모델·예측 → 공통 경로(C.*)도 그 데이터로 맞춤"""
    name = st.session_state.get("data") or (datasets() or [C.FEATURE_FILE.name])[0]
    C.use_data(name)
    if not (C.FINAL_DIR / "final_model.json").exists():
        st.error(f"최종 모델 없음: `{C.FINAL_DIR}`\n\n먼저 실행 → `python models/xgb.py --no-tune` → "
                 "`python analysis/compare.py` → `python analysis/final.py`")
        st.stop()
    return _load(name)


def predict_rows(D, X):
    """회원 행 → 최종 모델 이탈 확률 (앙상블 가중합)"""
    f = D["final"]
    return sum(w * f["models"][n].predict_proba(X.reindex(columns=f["columns"][n]))[:, 1] for n, w in f["components"].items())


def tier(D, p):
    return np.where(p >= D["high"], "고위험", np.where(p >= D["mid"], "중위험", "저위험"))


@st.cache_resource(show_spinner="전체 회원의 이탈 예측 확률 계산 중…")
def prediction_population(data_name, model):
    """운영 페이지에서 공유하는 전체 회원 특성, 예측 확률, 위험 등급."""
    data = _load(data_name)
    features = pd.concat([data["X_tr"], data["X_te"]])
    probabilities = pd.Series(predict_rows(data, features), index=features.index)
    tiers = pd.Series(tier(data, probabilities.to_numpy()), index=features.index)
    return features, probabilities, tiers


# ── SHAP ──
@st.cache_resource
def _background(data_name, n=100):
    D = _load(data_name)
    return D["X_tr"].sample(n, random_state=C.RANDOM_STATE)


def contrib(D, X):
    """회원 × 변수 기여도. 확률 기여(%p)로 환산: 합계 = 이 회원 확률 − 기준 확률"""
    m = D["final"]["models"][D["main"]]
    X = X.reindex(columns=D["final"]["columns"][D["main"]])
    kind = type(m).__name__
    if kind == "Pipeline" and type(m.steps[-1][1]).__name__ == "CatBoostClassifier":  # 범주 변환 + CatBoost
        X, m = m[:-1].transform(X), m.steps[-1][1]
        kind = "CatBoostClassifier"
    if kind == "CatBoostClassifier":
        from catboost import Pool
        c = m.get_feature_importance(Pool(X, cat_features=m.get_cat_feature_indices()), type="ShapValues")
        sv, base, logit = c[:, :-1], c[:, -1], True
    elif kind == "XGBClassifier":
        import xgboost
        c = m.get_booster().predict(xgboost.DMatrix(X), pred_contribs=True)
        sv, base, logit = c[:, :-1], c[:, -1], True
    elif kind == "LGBMClassifier":
        c = m.predict(X, pred_contrib=True)
        sv, base, logit = c[:, :-1], c[:, -1], True
    else:
        import shap
        try:
            e = shap.TreeExplainer(m)
            sv, base = e.shap_values(X), e.expected_value
            sv, base = (sv[..., 1], np.ravel(base)[-1]) if np.ndim(sv) == 3 else (sv, np.ravel(base)[-1])
        except Exception:  # 트리 아닌 모델 (logreg 등)
            bg = _background(D["data"]).reindex(columns=X.columns)
            e = shap.PermutationExplainer(lambda d: m.predict_proba(pd.DataFrame(d, columns=X.columns))[:, 1], bg)
            r = e(X)
            sv, base = r.values, r.base_values
        logit = False
    sv, base = np.asarray(sv, float), np.broadcast_to(np.asarray(base, float), (len(X),))
    if logit:  # log-odds → 확률 차이로 비례 배분
        sig = lambda z: 1 / (1 + np.exp(-z))
        tot = sv.sum(1)
        scale = np.where(np.abs(tot) > 1e-9, (sig(base + tot) - sig(base)) / np.where(tot == 0, 1, tot), 0)
        sv = sv * scale[:, None]
    return pd.DataFrame(sv, index=X.index, columns=X.columns)


@st.cache_data(show_spinner="위험 회원 원인 계산 중…")
def reasons(data_name, model):
    """전체 회원 중 고·중위험 예측 대상의 주요 예측 신호 3개."""
    D = _load(data_name)
    X, p, tiers = prediction_population(data_name, model)
    ids = p.loc[tiers.ne("저위험")].sort_values(ascending=False).index
    if ids.empty:
        return pd.DataFrame(columns=["r1", "r2", "r3", "cause"], index=ids)
    S = contrib(D, X.loc[ids])
    top = np.argsort(-S.values, axis=1)[:, :3]
    out = pd.DataFrame({f"r{k + 1}": S.columns[top[:, k]] for k in range(3)}, index=ids)
    out["cause"] = out["r1"].map(lambda c: CAUSE.get(c, "etc"))
    return out


@st.cache_data(show_spinner="전체 SHAP 계산 중…")
def global_importance(data_name, model, n=5000):
    D = _load(data_name)
    features, _, tiers = prediction_population(data_name, model)
    risk = features.loc[tiers.ne("저위험")]
    if risk.empty:
        return pd.Series(dtype=float)
    X = risk.sample(min(n, len(risk)), random_state=C.RANDOM_STATE)
    return contrib(D, X).abs().mean().sort_values(ascending=False)


# ── 메뉴 (사이드바 · 페이지 머리) ──  (번호, 메뉴 이름, 소속 페이지들 — 첫 페이지가 메뉴 링크)
MENU = [("이탈 관리", [("01", "이탈 현황 대시보드", ["이탈 현황"]),
                     ("02", "이탈 원인 및 패턴 분석", ["이탈 패턴 분석"]),
                     ("03", "이탈 위험 회원 관리", ["위험 회원 목록", "회원 상세 진단"]),
                     ("04", "리텐션 전략 및 캠페인", ["리텐션 액션", "캠페인 예산"])]),
        ("관리자", [("05", "모델 관리", ["모델 성능 비교"])])]
MENU_OF = {t: (n, m, ps) for _, items in MENU for n, m, ps in items for t in ps}  # 페이지 → 소속 메뉴


# ── UI 조각 ──  (카드 = 흰 박스, 같은 줄 카드는 같은 높이 / 조작 = 페이지 상단 바 / 등장·막대·도넛 애니메이션)
CSS = f"""<style>
.block-container {{padding-top: 3rem; max-width: 1440px;}}
[class*="st-key-card"], [class*="st-key-bar"] {{background:#fff; border-radius:18px; padding:1.1rem 1.3rem;
  box-shadow:0 1px 3px rgba(16,38,59,.06); animation:rise .45s ease both; transition:box-shadow .2s, transform .2s}}
[class*="st-key-card"]:hover {{box-shadow:0 8px 22px rgba(16,38,59,.10); transform:translateY(-2px)}}
[class*="st-key-bar"] {{border:1.5px solid #CDEFFB; border-top:4px solid {BRAND}; padding:1rem 1.3rem; gap:.6rem}}
/* 사이드바 폭 고정 (열어 둔 상태가 기본) */
section[data-testid="stSidebar"][aria-expanded="true"] {{width:272px !important; min-width:272px !important}}
section[data-testid="stSidebar"] {{border-right:1px solid #DCEAF2}}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {{border-radius:6px}}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] {{background:{SOFT[CYAN]}; box-shadow:inset 3px 0 0 {CYAN}}}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] span {{color:{INK}; font-weight:700}}
/* 같은 줄 카드 높이 맞춤: 열 → 세로 flex, 마지막 카드가 남은 높이를 채움 */
[data-testid="stColumn"]:has([class*="st-key-card"]) {{display:flex; flex-direction:column}}
[data-testid="stColumn"]:has([class*="st-key-card"]) > [data-testid="stVerticalBlock"] {{flex:1 0 auto}}
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-card"]):last-child {{flex:1 0 auto}}
[class*="st-key-card"] {{flex:1 0 auto !important}}
/* 카드 마지막 마크다운의 음수 여백(-1rem) 제거 → 아래 여백이 위와 같게 */
[class*="st-key-card"] > [data-testid="stElementContainer"]:last-child [data-testid="stMarkdownContainer"] {{margin-bottom:0}}
/* 조작 바: 라벨 한 줄 · 입력칸·버튼·토글 높이 40px · 모서리 통일 → 아래 기준선 정렬 */
[class*="st-key-bar"] [data-testid="stWidgetLabel"] p {{white-space:nowrap; overflow:hidden; text-overflow:ellipsis}}
[class*="st-key-bar"] button {{min-height:40px; white-space:nowrap; border-radius:.5rem}}
[class*="st-key-bar"] [data-testid="stButtonGroup"] div:has(> button) {{flex-wrap:nowrap}}
[class*="st-key-bar"] [data-testid="stButtonGroup"] button {{border-radius:0}}
[class*="st-key-bar"] [data-testid="stButtonGroup"] button:first-child {{border-radius:.5rem 0 0 .5rem}}
[class*="st-key-bar"] [data-testid="stButtonGroup"] button:last-child {{border-radius:0 .5rem .5rem 0}}
@keyframes rise {{from {{opacity:0; transform:translateY(10px)}} to {{opacity:1; transform:none}}}}
@keyframes grow {{from {{width:0}}}}
@property --p {{syntax:'<number>'; inherits:false; initial-value:0}}
@keyframes ring {{from {{--p:0}}}}
.crumb {{color:{GRAY}; font-size:.85rem; margin-bottom:.2rem}}
/* 메뉴 하위 탭 · 사이드바 활성 메뉴 */
.st-key-subnav {{gap:.3rem; border-bottom:1px solid #DCEAF2; margin:.2rem 0 .7rem}}
[class*="st-key-subnav_"] a {{border-radius:6px 6px 0 0; padding:.2rem .7rem}}
[class*="st-key-subnav_on"] a {{box-shadow:inset 0 -3px 0 {CYAN}; background:{SOFT[CYAN]}}}
[class*="st-key-subnav_on"] a span {{color:{INK}; font-weight:700}}
.st-key-nav_on a {{background:{SOFT[CYAN]}; box-shadow:inset 3px 0 0 {CYAN}}}
.st-key-nav_on a span {{color:{INK}; font-weight:700}}
.h1 {{font-size:1.9rem; font-weight:800; color:{NAVY}; line-height:1.3}}
.sub {{color:#4A5A6A; margin:.2rem 0 .9rem}}
.kpi {{background:#fff; border-radius:18px; padding:1rem 1.3rem; box-shadow:0 1px 3px rgba(16,38,59,.06); min-height:128px;
  animation:rise .45s ease both; transition:box-shadow .2s, transform .2s}}
.kpi:hover {{box-shadow:0 8px 22px rgba(16,38,59,.10); transform:translateY(-2px)}}
.kpi .l {{color:#4A5A6A; font-size:.88rem}} .kpi .v {{font-size:2rem; font-weight:800; margin:.15rem 0}} .kpi .s {{color:{GRAY}; font-size:.8rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis}}
.ttl {{font-weight:700; font-size:1.08rem; color:{NAVY}; margin-bottom:.5rem}} .ttl small {{color:{GRAY}; font-weight:400; margin-left:.4rem; font-size:.85rem}}
.bar-t {{font-weight:700; color:#0077A8; font-size:.9rem; margin-bottom:.2rem}}
.badge {{display:inline-block; padding:.14rem .6rem; border-radius:999px; font-size:.8rem; font-weight:700; margin:.1rem 0}}
.row {{display:flex; justify-content:space-between; font-size:.9rem; margin-top:.6rem}}
.track {{position:relative; height:9px; background:#E6EEF3; border-radius:6px; margin-top:.3rem}}
.fill {{position:absolute; left:0; top:0; height:9px; border-radius:6px; animation:grow .8s ease-out both}}
.hbar {{height:18px; border-radius:5px; animation:grow .8s ease-out both}}
.tick {{position:absolute; top:-4px; width:4px; height:17px; border-radius:2px; background:{CYAN}}}
/* 알림: 연한 배경 + 얇은 테두리 + 왼쪽 굵은 색 띠 */
.alert, .note, .warn {{border-radius:8px; padding:.75rem 1rem; font-size:.9rem; margin:.6rem 0 .5rem; border:1px solid;
  border-left-width:4px; color:{NAVY}; line-height:1.6}}
.alert b.t {{display:block; margin-bottom:.1rem}}
.note {{background:{SOFT[CYAN]}; border-color:{BORDER[CYAN]}; border-left-color:{CYAN}}}
.warn {{background:{SOFT[AMBER]}; border-color:{BORDER[AMBER]}; border-left-color:{AMBER}}}
.pill {{display:inline-block; min-width:64px; text-align:center; padding:.2rem .5rem; border-radius:999px; font-weight:700; font-size:.82rem}}
.donut {{width:150px; height:150px; flex:none; border-radius:50%; display:flex; align-items:center; justify-content:center;
  background:conic-gradient(var(--c) calc(var(--p) * 1%), #E6EEF3 0); animation:ring 1s ease-out both}}
.donut .hole {{width:112px; height:112px; border-radius:50%; background:#fff; display:flex; align-items:center; justify-content:center;
  font-size:2rem; font-weight:800; color:{NAVY}}}
.brand {{display:flex; align-items:center; gap:.6rem}} .brand .ic {{width:38px; height:38px; border-radius:8px; color:#fff; font-size:1.3rem;
 display:flex; align-items:center; justify-content:center; background:{BRAND}; color:{NAVY}}}
.nav-h {{color:{GRAY}; font-size:.7rem; font-weight:700; margin:1.1rem 0 .2rem .3rem; letter-spacing:.08em}}
.brand .t {{font-weight:800; font-size:1rem; line-height:1.2; color:{NAVY}}}
.brand .t small {{display:block; color:{GRAY}; font-weight:600; font-size:.7rem; letter-spacing:.08em}}
</style>"""


ALERT = {"danger": (RED, "⛔"), "warn": (AMBER, "⚠️"), "ok": (GREEN, "✅"), "info": (CYAN, "ℹ️")}


def alert(kind, head, text=""):
    """상태 알림 HTML: danger 고위험 · warn 주의 · ok 정상 · info 정보"""
    c, ic = ALERT[kind]
    return (f'<div class="alert" style="background:{SOFT[c]};border-color:{BORDER[c]};border-left-color:{c}">'
            f'<b class="t" style="color:{ink(c)}">{ic} {head}</b>{text}</div>')


def top(crumb, tag=""):
    """페이지 맨 위: 태그 · 메뉴 위치 · 같은 메뉴 페이지 탭"""
    num, menu, pages = MENU_OF[crumb]
    st.markdown(f'<span class="badge" style="float:right;background:{"#E3F5FC" if tag else "transparent"};color:{INK}">'
                f'{tag or "&nbsp;"}</span><div class="crumb">{num} {menu} / {crumb}</div>', unsafe_allow_html=True)
    if len(pages) > 1:  # 같은 메뉴의 페이지 = 탭처럼 표시
        P = st.session_state["pages"]
        with st.container(key="subnav", horizontal=True, width=190 * len(pages)):
            for i, pg in enumerate(pages):
                with st.container(key=f"subnav_{'on' if pg == crumb else 'off'}_{i}"):
                    st.page_link(P[pg], label=pg, icon=P[pg].icon)


def header(crumb, title, sub="", tag="", nxt=""):
    """페이지 머리: 메뉴 위치 · 하위 탭 / 제목 / 이 페이지가 하는 일 / 다음 단계"""
    top(crumb, tag)
    n = f'<span style="color:{INK};font-weight:600"> · 다음 단계: {nxt}</span>' if nxt else ""
    st.markdown(f'<div class="h1">{title}</div><div class="sub">{sub}{n}</div>', unsafe_allow_html=True)


def card(key):
    """흰 카드. 같은 줄(columns) 카드는 CSS로 가장 긴 카드 높이에 맞춰 늘어남"""
    return st.container(key=f"card_{key}", border=False)


def controls(key, text="⚙️ 조건 설정"):
    """페이지 상단 조작 바"""
    c = st.container(key=f"bar_{key}", border=False)
    c.markdown(f'<div class="bar-t">{text}</div>', unsafe_allow_html=True)
    return c


def gap():
    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)


def title(text, small=""):
    st.markdown(f'<div class="ttl">{text}<small>{small}</small></div>', unsafe_allow_html=True)


def kpi(label_, value, sub="", color=NAVY):
    st.markdown(f'<div class="kpi"><div class="l">{label_}</div><div class="v" style="color:{ink(color)}">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def badge(text, color):
    bg = {RED: "#FDE3E8", AMBER: "#FFF1D6", GREEN: "#DDF5EA", CYAN: "#E3F5FC"}.get(color, "#EEF2F5")
    return f'<span class="badge" style="background:{bg};color:{ink(color)}">{text}</span>'


def tier_color(t):
    return {"고위험": RED, "중위험": AMBER, "저위험": GREEN}[t]


def donut(p, color):
    """확률 도넛 (0 → p 로 채워지는 애니메이션)"""
    return f'<div class="donut" style="--p:{p * 100:.1f};--c:{color}"><div class="hole">{p:.0%}</div></div>'


def bar(text_l, text_r, frac, color=RED, tick=None):
    """좌우 텍스트 + 가로 막대 (frac 0~1), tick = 비교 기준 위치"""
    t = f'<div class="tick" style="left:{min(max(tick, 0), 1) * 100:.1f}%"></div>' if tick is not None else ""
    return (f'<div class="row"><span>{text_l}</span><span style="color:{GRAY}">{text_r}</span></div>'
            f'<div class="track"><div class="fill" style="width:{min(max(frac, 0), 1) * 100:.1f}%;background:{color}"></div>{t}</div>')


def shap_bars(S, values=None, n=8):
    """SHAP 좌우 막대 (빨강 = 이탈↑, 파랑 = 이탈↓), S = 변수별 기여(확률)"""
    s = S.head(n)
    mx = s.abs().max() or 1
    html = ""
    for c, v in s.items():
        w = abs(v) / mx * 45
        b = (f'<div class="hbar" style="margin-left:50%;width:{w}%;background:{RED}"></div>' if v > 0 else
             f'<div style="display:flex;justify-content:flex-end;width:50%"><div class="hbar" style="width:{w * 2}%;background:{CYAN}"></div></div>')
        val = f' <span style="color:{GRAY};font-size:.8rem">{fmt(c, values[c])}</span>' if values is not None else ""
        html += (f'<div style="display:flex;align-items:center;gap:.6rem;margin:.38rem 0"><div style="width:40%">{label(c)}{val}</div>'
                 f'<div style="flex:1">{b}</div><div style="width:58px;text-align:right;font-weight:700;color:'
                 f'{ink(RED) if v > 0 else INK}">{v * 100:+.1f}</div></div>')
    return html
