"""이탈 패턴 분석: 전체 회원(train+test) 기준 이탈률 KPI · 그룹별 이탈률 · 변수 구간별 이탈률 · 이탈/유지 가설 검정
상단: 전체 이탈자의 청취 행동 / 하단: 대상 회원(전체/자동갱신 끔)과 구간 분석 변수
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


def rate_chart(s, height=250, split_at=None):
    """그룹 → 이탈률 막대 (전체 평균 1.5배↑ 빨강, 평균↑ 연빨강, 이하 시안) + 평균 점선"""
    d = pd.DataFrame({"g": s.index.astype(str), "rate": s.values})
    d["c"] = np.where(d["rate"] > base_rate * 1.5, core.RED, np.where(d["rate"] > base_rate, "#F58CA0", core.CYAN))
    enc = alt.Chart(d).encode(x=alt.X("g:N", sort=list(d["g"]), title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12),
                                     scale=alt.Scale(paddingInner=.2, paddingOuter=.1)),
                              y=alt.Y("rate:Q", axis=None, scale=alt.Scale(domain=[0, max(d["rate"].max() * 1.15, base_rate * 1.3)])))
    bars = enc.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=44).encode(
        color=alt.Color("c:N", scale=None), tooltip=[alt.Tooltip("g:N", title="구간"), alt.Tooltip("rate:Q", title="이탈률", format=".1%")])
    text = enc.mark_text(dy=-9, fontWeight="bold").encode(text=alt.Text("rate:Q", format=".1%"))
    avg = alt.Chart(pd.DataFrame({"y": [base_rate]})).mark_rule(strokeDash=[4, 3], color=core.GRAY).encode(y="y:Q")
    chart = bars + text + avg
    if split_at is not None and 0 < split_at < len(d):
        divider = alt.Chart(alt.Data(values=[{}])).mark_rule(color="#CAD4DF", strokeWidth=1).encode(
            x=alt.value(alt.ExprRef(expr=f"width * {split_at} / {len(d)}")),
        )
        chart += divider
    st.altair_chart(chart.properties(height=height).configure_view(stroke=None), width="stretch")


def churn_share_chart(groups, order, title, description):
    counts = groups.value_counts().reindex(order, fill_value=0)
    data = counts.rename_axis("group").reset_index(name="count")
    data["share"] = data["count"] / len(groups)
    data["label"] = [f"{share:.1%} · {count:,}명" for share, count in zip(data["share"], data["count"])]
    summary = ", ".join(f"{group} {label}" for group, label in zip(data["group"], data["label"]))
    core.title(title, description)
    chart = alt.Chart(data).encode(
        y=alt.Y("group:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("share:Q", title="이탈자 중 비중",
                axis=alt.Axis(format="%", values=[0, .25, .5, .75, 1]),
                scale=alt.Scale(domain=[0, 1.2])),
    )
    bars = chart.mark_bar(color=core.BRAND, cornerRadiusEnd=4).encode(
        tooltip=[
            alt.Tooltip("group:N", title="구간"),
            alt.Tooltip("share:Q", title="이탈자 중 비중", format=".1%"),
            alt.Tooltip("count:Q", title="이탈자 수", format=","),
        ],
    )
    labels = chart.mark_text(align="left", dx=5).encode(text="label:N")
    st.altair_chart((bars + labels).properties(height=220, description=f"{title}. {summary}"),
                    width="stretch")


DAILY_LISTENING_BINS = (3600, [0, .5, 1, 2, 3, np.inf],
                        ["30분 미만", "30분~1시간 미만", "1~2시간 미만", "2~3시간 미만", "3시간 이상"])
TENURE_BINS = (1, [0, 365, 730, 1095, 1460, np.inf],
               ["1년 미만", "1~2년 미만", "2~3년 미만", "3~4년 미만", "4년 이상"])
TRANSACTION_BINS = (1, [1, 11, 21, 31, 41, np.inf],
                    ["1~10건", "11~20건", "21~30건", "31~40건", "41건 이상"])
INTERVAL_BINS = {
    "tx_cnt": TRANSACTION_BINS,
    "trx_cnt": TRANSACTION_BINS,
    "tenure_days": TENURE_BINS,
    "reg_days": TENURE_BINS,
    "secs_7d_sum": (3600, [0, 5, 10, 15, 20, np.inf],
                    ["5시간 미만", "5~10시간 미만", "10~15시간 미만", "15~20시간 미만", "20시간 이상"]),
    "secs_14d_sum": (3600, [0, 10, 20, 30, 40, np.inf],
                     ["10시간 미만", "10~20시간 미만", "20~30시간 미만", "30~40시간 미만", "40시간 이상"]),
    "secs_30d_sum": (3600, [0, 20, 40, 60, 80, np.inf],
                     ["20시간 미만", "20~40시간 미만", "40~60시간 미만", "60~80시간 미만", "80시간 이상"]),
    "secs_7d_mean": DAILY_LISTENING_BINS,
    "secs_14d_mean": DAILY_LISTENING_BINS,
    "secs_30d_mean": DAILY_LISTENING_BINS,
    "secs_trend_14d": (3600, [-np.inf, -10, -5, 5, 10, np.inf],
                       ["−10시간 미만", "−10~−5시간 미만", "−5~+5시간 미만", "+5~+10시간 미만", "+10시간 이상"]),
}


def interval_groups(values, variable):
    unit, edges, labels = INTERVAL_BINS[variable]
    return pd.cut(values / unit, edges, labels=labels, right=False).cat.add_categories("확인 불가").fillna("확인 불가")


core.header("이탈 패턴 분석", "회원 그룹별 이탈 패턴",
            f"전체 {len(XA):,}명 실측 데이터 기준 결제·갱신 · 이용 패턴별 이탈률 비교 및 가설 검증 (모델 미사용)",
            nxt="리텐션 액션 (원인별 대책)")

member_groups = ["전체", "자동갱신 끔"] if auto else ["전체"]

# ── 이탈자의 청취 행동 ──
churned = XA.loc[yA.eq(1)]
st.html(f'<div aria-hidden="true" style="height:4px;background:{core.BRAND};border-radius:4px"></div>')
st.subheader("이탈 회원의 청취 행동")
st.caption(f"전체 이탈자 {len(churned):,}명 기준")
if churned.empty:
    st.info("이탈로 분류된 회원이 없습니다.")
else:
    gap_col, trend_col = st.columns(2)
    with gap_col, core.card("churn_gap"):
        if gap:
            order = ["0~6일", "7~14일", "15~29일", "30일 이상"]
            groups = pd.cut(churned[gap], [-1, 6, 14, 29, np.inf], labels=order).astype("object")
            if groups.isna().any():
                order.append("확인 불가")
            churn_share_chart(groups.fillna("확인 불가"), order, "마지막 청취 후 경과일",
                              "관측 기준일로부터 마지막 청취 기록일까지")
        else:
            st.info("마지막 청취 후 경과일 데이터가 없습니다.")
    with trend_col, core.card("churn_trend"):
        listen = core.col(XA, *core.ROLE["listen14"])
        trend = core.col(XA, *core.ROLE["trend"])
        if listen and trend:
            current = churned[listen]
            change = churned[trend]
            previous = (current - change).clip(lower=0)
            relative = change.div(previous.where(previous.gt(0)))
            order = ["50% 이상 감소", "50% 미만 감소", "유지·증가", "직전 14일만 0초", "두 기간 모두 0초"]
            groups = pd.Series(np.select(
                [relative.le(-.5), relative.lt(0), previous.gt(0), current.gt(0)],
                order[:4], default=order[4],
            ), index=churned.index).where(current.notna() & change.notna())
            if groups.isna().any():
                order.append("확인 불가")
            churn_share_chart(groups.fillna("확인 불가"), order, "14일 청취량 변화",
                              "최근 14일과 직전 14일의 총 청취 시간 비교")
        else:
            st.info("14일 청취량 변화 데이터가 없습니다.")
core.gap()

# ── 기존 그룹별 이탈률 ──
st.subheader("그룹별 실제 이탈률")
top_variables = core.global_importance(D["data"], D["name"]).index[:15]
opts = [variable for variable in top_variables if variable in INTERVAL_BINS]
with core.controls("pat"):
    who = st.segmented_control("대상 회원", member_groups, default="전체", key="patterns_member_group",
                               help="sample_set의 자동갱신 끔에는 마지막 거래가 해지인 회원도 포함됩니다.") or "전체"
mask = pd.Series(True, index=XA.index) if who == "전체" or auto is None else XA[auto] < .5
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
    renewal_count = 0
    if auto:
        parts.update({"갱신 켬": y[X[auto] >= .5].mean(), "갱신 끔": y[X[auto] < .5].mean()})
        renewal_count = sum(pd.notna(rate) for rate in parts.values())
    if plan:
        parts.update({"30일권": y[X[plan] <= 31].mean(), "장기권": y[X[plan] >= 90].mean()})
    parts = {k_: v for k_, v in parts.items() if pd.notna(v)}
    if parts:
        rate_chart(pd.Series(parts), split_at=renewal_count)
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
    if opts:
        chart_heading, variable_picker = st.columns([3, 2], vertical_alignment="center")
        with variable_picker:
            var = st.selectbox("구간 이탈률을 볼 변수 (모델 중요도 순)", opts, format_func=core.label,
                               key="patterns_interval_variable")
        with chart_heading:
            core.title(f"{core.label(var)} 구간별 이탈률", "고정 구간 · 점선 = 전체 평균")
        groups = interval_groups(X[var], var)
        g = y.groupby(groups, observed=True).agg(["mean", "size"])
        rate_chart(pd.Series(g["mean"].values, index=[f"{s} ({n:,}명)" for s, n in zip(g.index, g["size"])]))
    else:
        st.info("고정 구간을 설정한 변수가 없습니다.")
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
