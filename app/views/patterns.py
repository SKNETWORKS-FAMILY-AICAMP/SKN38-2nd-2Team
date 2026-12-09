"""이탈 패턴 분석: 전체 회원(train+test) 기준 이탈률 KPI · 그룹별 이탈률 · 변수 구간별 이탈률 · 이탈/유지 가설 검정
상단 바 = 대상 회원(전체/자동갱신 켬/끔) + 구간 분석 변수
판정: p < 0.001 · 추측 방향 · |Cohen's d| ≥ 0.2 → 맞음 / 방향 맞지만 d 작음 → 맞지만 차이 작음 / 반대 방향 → 반대로 나옴
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from app import core

D = core.get()


@st.cache_resource
def full(data_name):
    return pd.concat([D["X_tr"], D["X_te"]]), pd.concat([D["y_tr"], D["y_te"]])


XA, yA = full(D["data"])
auto, plan, gap = (core.col(XA, *core.ROLE[k]) for k in ("auto", "plan", "gap"))
base_rate = yA.mean()


def rate_chart(s, height=250):
    """그룹 → 이탈률 막대 (전체 평균 1.5배↑ 빨강, 평균↑ 연빨강, 이하 시안) + 평균 점선"""
    d = pd.DataFrame({"g": s.index.astype(str), "rate": s.values})
    d["c"] = np.where(d["rate"] > base_rate * 1.5, core.RED, np.where(d["rate"] > base_rate, "#F58CA0", core.CYAN))
    enc = alt.Chart(d).encode(x=alt.X("g:N", sort=list(d["g"]), title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12)),
                              y=alt.Y("rate:Q", axis=None, scale=alt.Scale(domain=[0, max(d["rate"].max() * 1.15, base_rate * 1.3)])))
    bars = enc.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=44).encode(
        color=alt.Color("c:N", scale=None), tooltip=[alt.Tooltip("g:N", title="구간"), alt.Tooltip("rate:Q", title="이탈률", format=".1%")])
    text = enc.mark_text(dy=-9, fontWeight="bold").encode(text=alt.Text("rate:Q", format=".1%"))
    avg = alt.Chart(pd.DataFrame({"y": [base_rate]})).mark_rule(strokeDash=[4, 3], color=core.GRAY).encode(y="y:Q")
    st.altair_chart((bars + text + avg).properties(height=height).configure_view(stroke=None), use_container_width=True)


def bins(x, c):
    """구간: 값 종류 ≤ 6 → 값 그대로 / 한 값이 40%↑ → 그 값 따로 + 나머지 4분위 / 그 외 5분위"""
    if x.nunique() <= 6:
        return x.map(lambda v: core.fmt(c, v)), list(dict.fromkeys(core.fmt(c, v) for v in sorted(x.dropna().unique())))
    mode = x.mode().iloc[0]
    split = (x == mode).mean() >= .4
    rest = x[x != mode] if split else x
    q = pd.qcut(rest.rank(method="first"), 4 if split else 5, labels=False)
    rng = rest.groupby(q).agg(["min", "max"])
    name = {i: core.fmt(c, lo) if core.fmt(c, lo) == core.fmt(c, hi) else f"{core.fmt(c, lo)}~{core.fmt(c, hi)}" for i, (lo, hi) in rng.iterrows()}
    lab = q.map(name).reindex(x.index)
    if split:
        lab = lab.fillna(core.fmt(c, mode))
    order = sorted(lab.dropna().unique(), key=lambda s: x[lab == s].min())
    return lab, order


core.header("이탈 패턴 분석", "회원 그룹별 이탈 패턴",
            f"전체 {len(XA):,}명 실측 데이터 기준 결제·갱신 · 이용 패턴별 이탈률 비교 및 가설 검증 (모델 미사용)",
            nxt="리텐션 액션 (원인별 대책)")

# ── 상단 바 ──
opts = list(core.global_importance(D["data"], D["name"]).index[:15])
with core.controls("pat"):
    b = st.columns([1.3, 2], vertical_alignment="bottom")
    who = b[0].segmented_control("대상 회원", ["전체", "자동갱신 켬", "자동갱신 끔"] if auto else ["전체"], default="전체") or "전체"
    var = b[1].selectbox("구간 이탈률을 볼 변수 (모델 중요도 순)", opts, format_func=core.label)
mask = pd.Series(True, index=XA.index) if who == "전체" else (XA[auto] >= .5) == (who == "자동갱신 켬")
X, y = XA[mask], yA[mask]
core.gap()

# ── KPI ──
k = st.columns(4)
with k[0]:
    core.kpi(f"이탈률 ({who})", f"{y.mean():.1%}", f"{len(X):,}명 중 (실측)")
with k[1]:
    if auto:
        off = XA[auto] < .5
        core.kpi("자동갱신 끈 회원 이탈률", f"{yA[off].mean():.1%}", f"켠 회원 {yA[~off].mean():.1%} · 끈 회원 비중 {off.mean():.1%}", core.RED)
with k[2]:
    if gap:
        core.kpi("이탈자 평균 청취 공백", f"{X.loc[y == 1, gap].mean():.1f}일", f"유지 회원 {X.loc[y == 0, gap].mean():.1f}일")
with k[3]:
    if plan:
        core.kpi("30일 요금제 비율", f"{(X[plan] <= 31).mean():.0%}", f"장기권(90일+) {(X[plan] >= 90).mean():.1%}")
core.gap()

# ── 그룹별 이탈률 ──
c1, c2 = st.columns(2)
with c1, core.card("grp"):
    core.title("자동갱신 · 요금제별 이탈률", "점선 = 전체 평균")
    parts = {}
    if auto:
        parts.update({"갱신 켬": y[X[auto] >= .5].mean(), "갱신 끔": y[X[auto] < .5].mean()})
    if plan:
        parts.update({"30일권": y[X[plan] <= 31].mean(), "장기권": y[X[plan] >= 90].mean()})
    parts = {k_: v for k_, v in parts.items() if pd.notna(v)}
    if parts:
        rate_chart(pd.Series(parts))
        if auto and who == "전체":
            chi = stats.chi2_contingency(pd.crosstab(X[auto] >= .5, y))[1]
            st.caption("카이제곱 검정 p < 0.001 → 자동갱신 여부와 이탈은 관련 있음" if chi < .001 else f"카이제곱 p = {chi:.3f}")
    else:
        st.info("자동갱신·요금제 열이 없는 데이터입니다.")

with c2, core.card("gap"):
    if gap:
        core.title("마지막 청취 후 경과일별 이탈률", "점선 = 전체 평균")
        g = pd.cut(X[gap], [-1, 3, 7, 14, np.inf], labels=["0~3일", "4~7일", "8~14일", "15일+"])
        rate_chart(y.groupby(g, observed=True).mean(), height=215)
        st.markdown('<div class="note">ℹ️ 미접속 자체가 이탈은 아님. 실제 재구독하지 않은 회원의 만료 전 행동을 비교</div>',
                    unsafe_allow_html=True)
core.gap()

# ── 변수 구간별 이탈률 ──
with core.card("free"):
    lab, order = bins(X[var], var)
    g = y.groupby(lab).agg(["mean", "size"]).reindex(order)
    core.title(f"{core.label(var)} 구간별 이탈률", "한 값에 40% 이상 몰리면 그 값을 따로 · 점선 = 전체 평균")
    rate_chart(pd.Series(g["mean"].values, index=[f"{s} ({n:,}명)" for s, n in zip(g.index, g["size"])]))
core.gap()

# ── 가설 검정 ──
HYP = [("결제 주기가 짧을수록 이탈 ↑", "plan", "low"), ("자동갱신을 끄면 이탈 ↑", "auto", "low"),
       ("갱신 횟수가 적을수록 이탈 ↑", "tx", "low"), ("만료 전 청취가 줄면 이탈 ↑", "trend", "low"),
       ("마지막 청취 후 오래되면 이탈 ↑", "gap", "high"), ("곡을 끝까지 안 들으면 이탈 ↑", "full", "low"),
       ("해지 이력이 있으면 이탈 ↑", "cancel", "high"), ("청취 일수가 적을수록 이탈 ↑", ("total_day", "days_all"), "low")]
HYP = [(t_, core.col(X, *(core.ROLE[r_] if isinstance(r_, str) else r_)), s_) for t_, r_, s_ in HYP]  # 역할 → 이 데이터의 열
rows = []
for text, col, side in HYP:
    if col is None or X[col].nunique() < 2:
        continue
    a, b_ = X.loc[y == 1, col].dropna(), X.loc[y == 0, col].dropna()
    pv = stats.ttest_ind(a, b_, equal_var=False)[1]
    d = (a.mean() - b_.mean()) / np.sqrt((a.var() + b_.var()) / 2)
    right = (d > 0) == (side == "high")
    res = ("✔ 맞음" if pv < .001 and right and abs(d) >= .2 else "△ 맞지만 차이 작음" if pv < .001 and right
           else "✘ 반대로 나옴" if pv < .001 else "✘ 차이 없음")
    show = (lambda v: f"켬 {v:.0%}") if core.LABEL.get(col, ("", ""))[1] == "b" else (lambda v, c_=col: core.fmt(c_, v))
    size = "큼" if abs(d) >= .5 else "중간" if abs(d) >= .2 else "작음"
    rows.append({"추측 (가설)": text, "떠난 회원 평균": show(a.mean()), "남은 회원 평균": show(b_.mean()),
                 "차이 크기": f"{size} ({abs(d):.2f})", "판정": res})
with core.card("hyp"):
    core.title("이탈 가설 검증표", f"{who} · 떠난 회원과 남은 회원의 평균 비교")
    color = {"✔": "background-color:#DDF5EA;color:#0F7A4C", "△": "background-color:#FFF1D6;color:#9A5B00",
             "✘": "background-color:#FDE3E8;color:#C8294D"}
    st.dataframe(pd.DataFrame(rows).style.map(lambda v: color.get(str(v)[:1], ""), subset=["판정"]),
                 hide_index=True, width="stretch")
    st.markdown('<div class="note">✔ 맞음 = 떠난 회원 쪽이 추측한 방향으로 다르고, 그 차이가 우연이 아니며(Welch t, p&lt;0.001) 크기도 의미 있음(차이 크기 0.2 이상)'
                '<br>✘ 반대로 나옴 = 추측과 반대 방향 (예: 결제 주기는 떠난 회원이 오히려 더 김) → 대책 근거로 쓰지 않음'
                '<br>차이 크기 = 두 그룹 평균 차이 ÷ 표준편차 (Cohen\'s d) · 0.2 작음 · 0.5 큼</div>', unsafe_allow_html=True)
