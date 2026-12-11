"""이탈 패턴 분석: 전체 회원(train+test) 기준 이탈률 KPI · 그룹별 이탈률 · 변수 구간별 이탈률 · 이탈/유지 가설 검정
상단: 전체 이탈자의 청취 행동 / 하단: 대상 회원(이탈 위험/자동갱신 off)과 구간 분석 변수
가설표는 조건별 이탈·유지 인원을 고·중위험 회원 전체 대비 비중으로 비교한다.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from app import core

D = core.get()


@st.cache_resource
def full(data_name):
    return pd.concat([D["X_tr"], D["X_te"]]), pd.concat([D["y_tr"], D["y_te"]])


XA, yA = full(D["data"])
auto, plan, gap = (core.col(XA, *core.ROLE[k]) for k in ("auto", "plan", "gap"))
base_rate = yA.mean()


@st.cache_data(show_spinner="고·중위험 회원을 분류하는 중…")
def risk_members(data_name):
    data = core._load(data_name)
    features = pd.concat([data["X_tr"], data["X_te"]])
    tiers = core.tier(data, core.predict_rows(data, features))
    return features.index[np.isin(tiers, ["고위험", "중위험"])]


def cohort_mask(features, data_name, auto_column, cohort):
    if auto_column and cohort == "자동갱신 off":
        return features[auto_column].lt(.5)
    return features.index.isin(risk_members(data_name))


def rate_chart(s, height=250, reference_rate=base_rate, value_title="이탈률", scale_max=None):
    """기준 이탈률과 비교한 구간별 이탈률 막대"""
    d = pd.DataFrame({"g": s.index.astype(str), "rate": s.values})
    d["c"] = core.CYAN
    if reference_rate is not None:
        d["c"] = np.where(d["rate"] > reference_rate * 1.5, core.RED,
                          np.where(d["rate"] > reference_rate, "#F58CA0", core.CYAN))
    upper = scale_max or max(.01, d["rate"].max() * 1.15, (reference_rate or 0) * 1.3)
    enc = alt.Chart(d).encode(x=alt.X("g:N", sort=list(d["g"]), title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12),
                                     scale=alt.Scale(paddingInner=.2, paddingOuter=.1)),
                              y=alt.Y("rate:Q", axis=None, scale=alt.Scale(domain=[0, upper])))
    bars = enc.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=44).encode(
        color=alt.Color("c:N", scale=None), tooltip=[alt.Tooltip("g:N", title="구간"), alt.Tooltip("rate:Q", title=value_title, format=".1%")])
    text = enc.mark_text(dy=-9, fontWeight="bold").encode(text=alt.Text("rate:Q", format=".1%"))
    chart = bars + text
    if reference_rate is not None:
        avg = alt.Chart(pd.DataFrame({"y": [reference_rate]})).mark_rule(strokeDash=[4, 3], color=core.GRAY).encode(y="y:Q")
        chart += avg
    st.altair_chart(chart.properties(height=height).configure_view(stroke=None), width="stretch")


def composition_chart(groups, order):
    groups = groups.astype("object").fillna("확인 불가")
    counts = groups.value_counts().reindex(order, fill_value=0)
    if groups.eq("확인 불가").any():
        counts.loc["확인 불가"] = groups.eq("확인 불가").sum()
    # 소수점 한 자리 표시에서도 범주별 비중의 합계를 100%로 맞춘다.
    units, remainders = np.divmod(counts.to_numpy() * 1000, len(groups))
    units[np.argsort(-remainders, kind="stable")[:1000 - units.sum()]] += 1
    shares = pd.Series(units / 1000, index=counts.index)
    rate_chart(shares, reference_rate=None, value_title="이탈자 중 비중", scale_max=1.12)


def churn_share_chart(groups, order, title, description):
    counts = groups.value_counts().reindex(order, fill_value=0)
    data = counts.rename_axis("group").reset_index(name="count")
    data["share"] = data["count"] / len(groups)
    data["label"] = [f"{share:.1%} · {count:,}명" for share, count in zip(data["share"], data["count"])]
    summary = ", ".join(f"{group} {label}" for group, label in zip(data["group"], data["label"]))
    core.title(title)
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
    st.altair_chart((bars + labels).properties(height=300, description=f"{title}. {summary}"),
                    width="stretch")
    st.caption(description)


# 0시간은 관측 청취량이 양수인 회원과 별도로 표시한다.
POSITIVE_HOURS = np.nextafter(0.0, 1.0)
INTERVAL_BINS = {
    "secs_14d_sum": (3600, [0, POSITIVE_HOURS, 5, 10, 20, 40, np.inf],
                     ["0시간", "0초 초과~5시간 미만", "5~10시간 미만", "10~20시간 미만",
                      "20~40시간 미만", "40시간 이상"]),
    "secs_30d_mean": (3600, [0, POSITIVE_HOURS, .25, .5, 1, 2, np.inf],
                      ["0시간", "0초 초과~15분 미만", "15~30분 미만", "30분~1시간 미만",
                       "1~2시간 미만", "2시간 이상"]),
    "tenure_days": (1, [0, 365, 730, 1095, 1460, np.inf],
                    ["1년 미만", "1~2년 미만", "2~3년 미만", "3~4년 미만", "4년 이상"]),
}


def interval_groups(values, variable):
    unit, edges, labels = INTERVAL_BINS[variable]
    return pd.cut(values / unit, edges, labels=labels, right=False).cat.add_categories("확인 불가").fillna("확인 불가")


core.header("이탈 패턴 분석", "회원 그룹별 이탈 패턴",
            f"전체 {len(XA):,}명의 실측 이탈 결과로 결제·갱신과 이용 패턴을 비교합니다.",
            nxt="리텐션 액션 (원인별 대책)")

member_groups = ["이탈 위험", "자동갱신 off"] if auto else ["이탈 위험"]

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
    st.html(
        '<div class="note" style="text-align:center">'
        '막대 비중 = 해당 구간의 이탈자 수 ÷ 전체 이탈자 수'
        '</div>'
    )
core.gap()

# ── 기존 그룹별 이탈률 ──
st.subheader("그룹별 실제 이탈률")
opts = [variable for variable in INTERVAL_BINS if variable in XA]
with core.controls("pat"):
    who = st.segmented_control("대상 회원", member_groups, default="이탈 위험", key="patterns_group_cohort",
                               help="이탈 위험은 고·중위험 회원입니다. 자동갱신 off는 위험 등급과 관계없이 집계하며, 마지막 거래가 해지인 회원도 포함합니다.") or "이탈 위험"
mask = cohort_mask(XA, D["data"], auto, who)
X, y = XA[mask], yA[mask]
core.gap()

# ── KPI ──
k = st.columns(4)
rate_card, off_card = (k[1], k[0]) if who == "이탈 위험" and auto else (k[0], k[1])
with rate_card:
    core.kpi(f"이탈률 ({who})", f"{y.mean():.1%}", f"{len(X):,}명 중 (실측)")
with off_card:
    if who == "자동갱신 off":
        core.kpi("실제 이탈률", f"{y.mean():.1%}", f"{int(y.eq(1).sum()):,} / {len(y):,}명", core.RED)
    elif auto:
        off = X[auto].lt(.5)
        core.kpi("자동갱신 off 비율", f"{off.mean():.1%}", f"{int(off.sum()):,} / {len(X):,}명", core.RED)
with k[2]:
    if gap:
        core.kpi("이탈자 평균 청취 공백", f"{X.loc[y == 1, gap].mean():.1f}일", f"유지 회원 {X.loc[y == 0, gap].mean():.1f}일")
with k[3]:
    if plan:
        core.kpi("30일 요금제 비율", f"{(X[plan] <= 31).mean():.0%}", f"장기권(90일+) {(X[plan] >= 90).mean():.1%}")
core.gap()

# ── 그룹별 청취·요금제 비교 ──
show_off_rates = who == "자동갱신 off"
selected_churned = X.loc[y.eq(1)]
if show_off_rates:
    st.caption(f"자동갱신 off 회원 {len(X):,}명 기준 · 막대는 각 구간의 이탈률 · 점선 = 전체 평균")
elif not selected_churned.empty:
    st.caption(f"이탈자 {len(selected_churned):,}명 기준 · 그래프별 합계 100%")
else:
    st.caption("해당 대상에 이탈자가 없습니다.")
st.html("""
    <style>
    .st-key-patterns_renewal_chart {border-right: 1px solid #CAD4DF; padding-right: .7rem}
    @media (max-width: 640px) {
        .st-key-patterns_renewal_chart {border-right: 0; border-bottom: 1px solid #CAD4DF; padding-right: 0}
    }
    </style>
""")
c1, c2 = st.columns(2)
with c1, core.card("grp"):
    renewal_col, plan_col = st.columns([2, 3])
    with renewal_col, st.container(key="patterns_renewal_chart"):
        st.html('<h4 class="ttl" style="text-align:center">자동갱신</h4>')
        if auto and show_off_rates and not y.empty:
            rate_chart(pd.Series({"갱신 OFF": y.mean()}), scale_max=1.12)
        elif auto and not selected_churned.empty:
            values = selected_churned[auto]
            order = ["갱신 ON", "갱신 OFF"]
            groups = values.ge(.5).map({True: order[0], False: order[1]}).where(values.notna())
            composition_chart(groups, order)
    with plan_col:
        st.html('<h4 class="ttl" style="text-align:center">요금제</h4>')
        if plan and show_off_rates and not y.empty:
            rates = pd.Series({"30일권": y[X[plan].le(31)].mean(), "장기권": y[X[plan].ge(90)].mean()}).dropna()
            if not rates.empty:
                rate_chart(rates, scale_max=1.12)
        elif plan and not selected_churned.empty:
            order = ["30일 미만", "30일권", "31~89일", "90일+"]
            groups = pd.cut(selected_churned[plan], [0, 29, 30, 89, np.inf], labels=order)
            composition_chart(groups, order)

with c2, core.card("gap"):
    core.title("마지막 청취 후 경과일별 이탈률" if show_off_rates else "마지막 청취 후 경과일")
    if gap and show_off_rates and not y.empty:
        groups = pd.cut(X[gap], [-1, 3, 7, 14, np.inf], labels=["0~3일", "4~7일", "8~14일", "15일+"])
        rates = y.groupby(groups, observed=True).mean()
        if not rates.empty:
            rate_chart(rates, height=215)
    elif gap and not selected_churned.empty:
        order = ["0~3일", "4~7일", "8~14일", "15일+"]
        groups = pd.cut(selected_churned[gap], [-1, 3, 7, 14, np.inf], labels=order).astype("object")
        if "total_day" in selected_churned and selected_churned["total_day"].eq(0).any():
            order.append("청취 기록 없음")
            groups = groups.mask(selected_churned["total_day"].eq(0), "청취 기록 없음")
        composition_chart(groups, order)
    if gap:
        st.markdown('<div class="note">미접속 자체가 이탈은 아님.</div>',
                    unsafe_allow_html=True)
core.gap()

# ── 변수 구간별 이탈률 ──
with core.card("free"):
    if opts:
        risk_mask = X.index.isin(risk_members(D["data"]))
        risk_X, risk_y = X.loc[risk_mask], y.loc[risk_mask]
        chart_heading, variable_picker = st.columns([3, 2], vertical_alignment="center")
        with variable_picker:
            var = st.selectbox("구간별 이탈 비중을 볼 변수", opts, format_func=core.label,
                               key="patterns_interval_variable")
        with chart_heading:
            core.title(f"{core.label(var)} 구간별 이탈 비중", f"고·중위험 회원 전체 {len(risk_y):,}명 기준")
        if risk_y.empty:
            st.info("선택한 대상에 고·중위험으로 분류된 회원이 없습니다.")
        else:
            groups = interval_groups(risk_X[var], var)
            churn_counts = risk_y.groupby(groups, observed=True).sum()
            shares = churn_counts / len(risk_y)
            shares.index = [f"{group} (이탈 {count:,}명)" for group, count in churn_counts.items()]
            st.caption("막대 비중 = 해당 구간 이탈자 수 ÷ 고·중위험 회원 전체 수")
            retained_count = int(risk_y.eq(0).sum())
            st.caption(f"이탈 방어 {retained_count / len(risk_y):.1%} · {retained_count:,}명")
            rate_chart(shares, reference_rate=None, value_title="고·중위험 전체 대비 이탈 비중")
    else:
        st.info("고정 구간을 설정한 변수가 없습니다.")
core.gap()

# ── 이탈 가설 검증표 ──
def hypothesis_rows(features, observed):
    conditions = [
        ("마지막 요금제 31일 이하", core.ROLE["plan"], lambda s: s.between(1, 31)),
        ("자동갱신 끔", core.ROLE["auto"], lambda s: s.lt(.5)),
        ("최근 14일 청취량 감소", core.ROLE["trend"], lambda s: s.lt(0)),
        ("마지막 청취 후 8일 이상", core.ROLE["gap"], lambda s: s.ge(8)),
        ("과거 해지 기록 있음", core.ROLE["cancel"], lambda s: s.gt(0)),
        ("관측 기간 중 청취 기록 90일 미만", ("total_day", "days_all"), lambda s: s.between(0, 89)),
    ]
    rows = []
    for label, columns, matches in conditions:
        column = core.col(features, *columns)
        if column is None:
            continue
        result = observed.loc[matches(features[column])]
        rows.append({
            "비교 조건": label,
            "이탈": int(result.eq(1).sum()),
            "유지": int(result.eq(0).sum()),
        })
    return rows


with core.card("hyp"):
    hyp_heading = st.container()
    hyp_group = st.segmented_control("대상 회원", member_groups, default="이탈 위험",
                                     key="patterns_hypothesis_cohort", width="stretch") or "이탈 위험"
    hyp_mask = cohort_mask(XA, D["data"], auto, hyp_group)
    denominator_label = "자동갱신 off 전체 회원" if hyp_group == "자동갱신 off" else "고·중위험 회원 전체"
    hyp_X, hyp_y = XA.loc[hyp_mask], yA.loc[hyp_mask]
    denominator = len(hyp_y)
    with hyp_heading:
        core.title("이탈 가설 검증표", f"{denominator_label} {denominator:,}명 기준")
    if hyp_y.empty:
        st.info("해당 대상에 포함되는 회원이 없습니다.")
    else:
        rows = hypothesis_rows(hyp_X, hyp_y)
        if rows:
            table = pd.DataFrame(rows)
            table["이탈 비중"] = table["이탈"].map(lambda count: f"{count / denominator:.1%} · {count:,}명")
            table["유지 비중"] = table["유지"].map(lambda count: f"{count / denominator:.1%} · {count:,}명")
            st.dataframe(table[["비교 조건", "이탈 비중", "유지 비중"]], hide_index=True, width="stretch")
            st.caption(f"각 비중 = 해당 조건의 이탈자 또는 유지자 수 ÷ {denominator_label} 수")
            st.caption("한 회원이 여러 조건에 해당할 수 있어 행별 비중은 합산하지 않습니다.")
        else:
            st.info("비교 조건에 사용할 데이터가 없습니다.")
