"""고·중위험 예측 대상의 가입·이용 특성 분석."""
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from app import core

D = core.get()
all_features, probabilities, tiers = core.prediction_population(D["data"], D["name"])
XA = all_features.loc[tiers.ne("저위험")]
auto, plan, gap = (core.col(all_features, *core.ROLE[k]) for k in ("auto", "plan", "gap"))


def cohort_mask(features, risk_tiers, auto_column, cohort):
    if auto_column and cohort == "자동갱신 OFF":
        return features[auto_column].lt(.5)
    return risk_tiers.ne("저위험")


def listening_change_groups(current, change):
    previous = (current - change).clip(lower=0)
    relative = change.div(previous.where(previous.gt(0)))
    order = ["50% 이상 감소", "50% 미만 감소", "유지·증가", "두 기간 모두 0초"]
    groups = np.select(
        [relative.le(-.5), relative.lt(0), previous.gt(0) | current.gt(0)],
        order[:3], default=order[3],
    )
    return pd.Series(groups, index=current.index).where(current.notna() & change.notna()), order


def churn_share_chart(groups, order, title, description):
    counts = groups.value_counts().reindex(order, fill_value=0)
    data = counts.rename_axis("group").reset_index(name="count")
    data["share"] = data["count"] / len(groups)
    data["color"] = np.where(data["count"].eq(data["count"].max()), core.RED, core.BRAND)
    data["label"] = [f"{share:.1%} · {count:,}명" for share, count in zip(data["share"], data["count"])]
    summary = ", ".join(f"{group} {label}" for group, label in zip(data["group"], data["label"]))
    core.title(title)
    chart = alt.Chart(data).encode(
        y=alt.Y("group:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("share:Q", title="예측 대상 중 비중",
                axis=alt.Axis(format="%", values=[0, .25, .5, .75, 1]),
                scale=alt.Scale(domain=[0, 1.2])),
    )
    bars = chart.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("group:N", title="구간"),
            alt.Tooltip("share:Q", title="예측 대상 중 비중", format=".1%"),
            alt.Tooltip("count:Q", title="회원 수", format=","),
        ],
    )
    labels = chart.mark_text(align="left", dx=5).encode(text="label:N")
    st.altair_chart((bars + labels).properties(height=300, description=f"{title}. {summary}"),
                    width="stretch")
    st.caption(description)


# 0시간은 관측 청취량이 양수인 회원과 별도로 표시한다.
POSITIVE_HOURS = np.nextafter(0.0, 1.0)
DAILY_LISTENING_BINS = (3600, [0, POSITIVE_HOURS, .25, .5, 1, 2, np.inf],
                        ["0시간", "0초 초과~15분 미만", "15~30분 미만", "30분~1시간 미만",
                         "1~2시간 미만", "2시간 이상"])
INTERVAL_BINS = {
    "last_ok_renew": (1, [0, .5, 2], ["갱신 OFF", "갱신 ON"]),
    "days_since_last_log": (1, [0, 4, 8, 15, np.inf], ["0~3일", "4~7일", "8~14일", "15일 이상"]),
    "tx_cnt": (1, [1, 6, 11, 21, 30, np.inf],
               ["1~5건", "6~10건", "11~20건", "21~29건", "30건 이상"]),
    "cancel_ratio": (1, [0, POSITIVE_HOURS, .05, .1, .2, np.inf],
                     ["0%", "0% 초과~5% 미만", "5~10% 미만", "10~20% 미만", "20% 이상"]),
    "daily_plan_price": (1, [0, 2, 4, 6, 8, np.inf],
                         ["2 미만", "2~4 미만", "4~6 미만", "6~8 미만", "8 이상"]),
    "secs_14d_sum": (3600, [0, POSITIVE_HOURS, 1, 3, 5, 10, 20, np.inf],
                     ["0시간", "0초 초과~1시간 미만", "1~3시간 미만", "3~5시간 미만",
                      "5~10시간 미만", "10~20시간 미만", "20시간 이상"]),
    "secs_7d_sum": (3600, [0, POSITIVE_HOURS, 1, 5, 10, np.inf],
                    ["0시간", "0초 초과~1시간 미만", "1~5시간 미만", "5~10시간 미만", "10시간 이상"]),
    "secs_30d_mean": DAILY_LISTENING_BINS,
    "total_day": (1, [0, 1, 90, 180, 365, np.inf],
                  ["0일", "1~89일", "90~179일", "180~364일", "365일 이상"]),
    "secs_7d_mean": DAILY_LISTENING_BINS,
    "tenure_days": (1, [0, 365, 730, 1095, 1460, np.inf],
                    ["1년 미만", "1~2년 미만", "2~3년 미만", "3~4년 미만", "4년 이상"]),
    "secs_30d_sum": (3600, [0, POSITIVE_HOURS, 5, 20, 40, np.inf],
                     ["0시간", "0초 초과~5시간 미만", "5~20시간 미만", "20~40시간 미만", "40시간 이상"]),
    "ratio_25": (1, [0, .1, .2, .3, .5, np.inf],
                 ["10% 미만", "10~20% 미만", "20~30% 미만", "30~50% 미만", "50% 이상"]),
    "secs_14d_mean": DAILY_LISTENING_BINS,
    "secs_trend_14d": (3600, [-np.inf, -5, -1, 1, 5, np.inf],
                       ["−5시간 미만", "−5~−1시간 미만", "−1~+1시간 미만",
                        "+1~+5시간 미만", "+5시간 이상"]),
}


def interval_groups(values, variable):
    unit, edges, labels = INTERVAL_BINS[variable]
    return pd.cut(values / unit, edges, labels=labels, right=False).cat.add_categories("확인 불가").fillna("확인 불가")


def render_interval_counts(counts, vertical=False, compact=False, category_colors=None):
    labels = []
    for category in counts.index:
        short = category
        if compact:
            short = short.replace("초 초과", "").replace("% 초과", "").replace(" 이상", "+")
            if short.endswith(" 미만"):
                short = short.removesuffix(" 미만")
                if "~" not in short:
                    short = f"~{short}"
        labels.append(short)
    intervals = pd.DataFrame({"구간": labels, "범위": counts.index.astype(str), "회원": counts.to_numpy()})
    intervals["비중"] = intervals["회원"] / counts.sum()
    intervals["색상"] = (intervals["범위"].map(category_colors).fillna(core.GRAY) if category_colors else
                       np.where(intervals["회원"].eq(intervals["회원"].max()), core.RED, core.CYAN))
    if vertical:
        chart = alt.Chart(intervals).encode(
            x=alt.X("구간:N", sort=labels, title=None, axis=alt.Axis(labelAngle=-28, labelOverlap=False, labelLimit=100)),
            y=alt.Y("비중:Q", title=None, axis=None, scale=alt.Scale(domain=[0, max(.05, intervals["비중"].max() * 1.2)])),
        )
        bar_style = {"cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4}
        text_style = {"dy": -9}
    else:
        chart = alt.Chart(intervals).encode(
            y=alt.Y("구간:N", sort=labels, title=None, axis=alt.Axis(labelLimit=145, labelPadding=6)),
            x=alt.X("비중:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 1.19])),
        )
        bar_style = {"cornerRadiusEnd": 4, "size": 15}
        text_style = {"align": "left", "dx": 6}
    bars = chart.mark_bar(**bar_style).encode(
        color=alt.Color("색상:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("범위:N"), alt.Tooltip("회원:Q", format=","), alt.Tooltip("비중:Q", format=".1%")]
    )
    values = chart.mark_text(color=core.NAVY, fontWeight=600, **text_style).encode(
        text=alt.Text("비중:Q", format=".1%")
    )
    height = 225 if vertical else max(140, len(counts) * 33)
    st.altair_chart((bars + values).properties(height=height).configure_view(stroke=None),
                    width="stretch", alt="선택한 변수 구간별 회원 비중. 자세한 구간 경계와 인원은 툴팁에 표시됩니다.")


SIGNAL_LABELS = {
    "last_ok_renew": "자동갱신 꺼짐·해지",
    "days_since_last_log": "마지막 청취 후 경과일",
    "cancel_ratio": "해지 거래 비율",
    "secs_7d_sum": "최근 7일 청취 시간",
    "secs_14d_sum": "최근 14일 청취 시간",
    "tx_cnt": "거래 횟수",
}


@st.cache_data(show_spinner="예측 신호 계산 중…")
def positive_contributions(data_name, model, cohort):
    data = core._load(data_name)
    features, _, risk_tiers = core.prediction_population(data_name, model)
    renewal = core.col(features, *core.ROLE["auto"])
    selected = features.loc[cohort_mask(features, risk_tiers, renewal, cohort)]
    return core.contrib(data, selected).clip(lower=0) if not selected.empty else pd.DataFrame(index=selected.index)


def render_prediction_signals(contributions):
    average = contributions.mean()
    top = average.loc[average.gt(0)].nlargest(8)
    if top.empty:
        st.info("표시할 양의 예측 기여도가 없습니다.")
        return

    rows = []
    for rank, (feature, value) in enumerate(top.items(), start=1):
        label = escape(SIGNAL_LABELS.get(feature, core.label(feature)))
        rows.append(
            f'<li><span aria-hidden="true">{rank}</span><div><div class="signals-line">'
            f'<strong>{label}</strong><small>{value * 100:.2f}%p</small></div>'
            f'<div class="signals-track" aria-hidden="true"><span style="width:{value / top.iloc[0]:.2%}"></span></div></div></li>'
        )
    st.html(
        "<style>"
        ".patterns-signals {list-style:none; margin:0; padding:0; color:#10263b}"
        ".patterns-signals li {display:grid; grid-template-columns:1.1rem minmax(0,1fr); gap:.45rem; margin:0 0 .62rem}"
        ".signals-line {display:flex; justify-content:space-between; align-items:baseline; gap:.4rem}"
        ".signals-line small {color:#5f6f7e; white-space:nowrap; font-variant-numeric:tabular-nums}"
        ".signals-track {height:5px; border-radius:8px; background:#e6eef3; margin-top:.32rem}"
        ".signals-track span {display:block; height:100%; background:#139fd6; border-radius:inherit}"
        f".patterns-signals li:first-child .signals-track span {{background:{core.RED}}}"
        "</style>"
        f'<ol class="patterns-signals" role="list">{"".join(rows)}</ol>'
    )
    st.caption("%p는 예측 확률을 높인 평균 기여도입니다. 막대 길이는 가장 큰 기여도 기준입니다.")


core.header("이탈 패턴 분석", "이탈 원인 및 패턴 분석",
            f"전체 회원 {len(all_features):,}명에서 고·중위험 또는 자동갱신 OFF 회원의 이용 패턴을 비교합니다.",
            nxt="리텐션 액션 (원인별 대책)")

member_groups = ["고·중위험", "자동갱신 OFF"] if auto else ["고·중위험"]

# ── 기존 그룹별 이탈률 ──
st.subheader("회원 그룹별 비교")
opts = [variable for variable in INTERVAL_BINS if variable in XA]
with core.controls("pat"):
    who = st.segmented_control("대상 회원", member_groups, default="고·중위험", key="patterns_group_cohort",
                               help="자동갱신 OFF는 위험 등급과 관계없이 집계하며, 마지막 거래가 해지인 회원도 포함합니다.") or "고·중위험"
mask = cohort_mask(all_features, tiers, auto, who)
X = all_features.loc[mask]
selected_count = len(X)
is_off = who == "자동갱신 OFF"
trend = core.col(X, *core.ROLE["trend"])
gap_order = ["0~3일", "4~7일", "8~14일", "15일 이상", "청취 기록 없음"]
gap_groups = pd.Series(dtype=object)
if gap:
    gap_groups = pd.cut(X[gap], [0, 4, 8, 15, np.inf], labels=gap_order[:4], right=False).astype(object)
    if "total_day" in X:
        gap_groups = gap_groups.mask(X["total_day"].eq(0), "청취 기록 없음")
    gap_groups = gap_groups.fillna("확인 불가")

if is_off:
    behavior_title = "15일 이상 청취 공백"
    behavior_chart_title = "자동갱신 OFF 회원의 청취 공백"
    behavior_order = gap_order
    behavior_groups = gap_groups
    behavior_count = int(gap_groups.eq("15일 이상").sum())
    behavior_detail = "공백 15일 이상 · 기록 없음 별도"
else:
    behavior_title = "최근 14일 청취 감소"
    behavior_chart_title = "최근 2주 청취 시간 증감 비교"
    behavior_order = []
    behavior_groups = pd.Series(dtype=object)
    listen = core.col(X, *core.ROLE["listen14"])
    if listen and trend:
        behavior_groups, behavior_order = listening_change_groups(X[listen], X[trend])
    behavior_count = int(X[trend].lt(0).sum()) if trend else 0
    behavior_detail = "직전 2주 대비"

has_behavior = bool(selected_count and (gap if is_off else trend))
behavior_rate = f"{behavior_count / selected_count:.1%}" if has_behavior else "—"
gap_detail_groups = gap_groups
gap_detail_order = gap_order
if is_off and gap:
    long_gap_order = ["15~29일", "30~59일", "60일 이상"]
    long_gap_groups = pd.cut(X[gap], [15, 30, 60, np.inf], labels=long_gap_order, right=False).astype(object)
    gap_detail_groups = gap_groups.where(gap_groups.ne("15일 이상"), long_gap_groups)
    gap_detail_order = [*gap_order[:3], *long_gap_order, "청취 기록 없음"]
plan_order = ["30일 미만", "30일권", "31~89일", "90일+"]
plan_groups = pd.Series(dtype=object)
if plan:
    plan_groups = pd.cut(X[plan], [0, 30, 31, 90, np.inf], labels=plan_order, right=False).astype(object)

core.gap()
k = st.columns(4)
with k[0]:
    if is_off:
        detail = f"전체 {len(all_features):,}명 중 {selected_count / len(all_features):.1%} · 저위험 포함"
    else:
        detail = f"전체 회원의 {selected_count / len(all_features):.1%}"
        if auto and selected_count:
            detail += f" · 자동갱신 OFF {X[auto].lt(.5).mean():.1%}"
    core.kpi("대상 회원 수", f"{selected_count:,}명", detail, core.RED)
with k[1]:
    detail = f"{behavior_count:,}명 · {behavior_detail}" if has_behavior else "집계할 데이터 없음"
    core.kpi(behavior_title, behavior_rate, detail, core.INK)
with k[2]:
    if gap and selected_count:
        gap_days = X[gap].where(X[gap].ge(0), 0)
        if "total_day" in X:
            gap_days = gap_days.where(X["total_day"].gt(0), 0)
        core.kpi("청취 공백", f"{gap_days.mean():.1f}일", "선택 회원 평균 · 기록 없음은 0일")
    else:
        core.kpi("청취 공백", "—", "집계할 데이터 없음")
with k[3]:
    if plan and selected_count:
        core.kpi("30일 요금제 비율", f"{plan_groups.eq('30일권').mean():.1%}",
                 f"장기권(90일+) {plan_groups.eq('90일+').mean():.1%}")
    else:
        core.kpi("30일 요금제 비율", "—", "집계할 데이터 없음")
core.gap()

# ── 상단 카드와 같은 순서의 구성 그래프 ──
st.caption(f"선택 회원 {selected_count:,}명 기준 · 각 그래프는 상단 지표의 구성을 보여줍니다.")
charts = [
    ("tiers", "대상 회원의 위험 등급", tiers.loc[X.index], ["고위험", "중위험", "저위험"],
     "선택 회원을 모델의 위험 등급별로 나눈 비중"),
    ("behavior", behavior_chart_title, behavior_groups, behavior_order, behavior_detail),
    ("gap", "청취 공백 구간별 분포", gap_detail_groups, gap_detail_order,
     "마지막 청취일부터 경과한 일수 · 청취 기록 없음은 별도로 표시"),
    ("plan", "요금제 기간별 분포", plan_groups, plan_order,
     "30일권은 정확히 30일인 요금제 · 장기권은 90일 이상"),
]
for index, (key, title, categories, order, description) in enumerate(charts):
    if index % 2 == 0:
        chart_columns = st.columns(2)
    with chart_columns[index % 2], core.card(f"patterns_summary_{key}"):
        core.title(title)
        if categories.empty:
            st.info("해당 구간을 집계할 데이터가 없습니다.")
        else:
            counts = categories.fillna("확인 불가").value_counts()
            chart_order = list(dict.fromkeys([*order, *counts.index]))
            counts = counts.reindex(chart_order, fill_value=0)
            grade_colors = {"고위험": core.RED, "중위험": "#e3a91b", "저위험": core.GREEN} if key == "tiers" else None
            render_interval_counts(counts.loc[counts.gt(0)], category_colors=grade_colors)
            st.caption(description)
core.gap()

# ── 변수 구간별 회원 비중 ──
interval_col, reference_col = st.columns(2)
with interval_col, core.card("free"):
    if opts:
        chart_heading = st.container()
        var = st.selectbox("구간별 회원 비중을 볼 변수", opts,
                           index=opts.index("secs_14d_sum") if "secs_14d_sum" in opts else 0,
                           format_func=core.label, key="patterns_interval_variable")
        with chart_heading:
            core.title(f"{core.label(var)} 구간별 회원 비중", f"선택 대상 {len(X):,}명 기준")
        if X.empty:
            st.info("선택한 대상에 회원이 없습니다.")
        else:
            groups = interval_groups(X[var], var)
            if var == "days_since_last_log" and "total_day" in X:
                groups = groups.cat.add_categories("청취 기록 없음").mask(X["total_day"].eq(0), "청취 기록 없음")
            counts = groups.value_counts(sort=False)
            st.caption("막대 비중 = 해당 구간 회원 수 ÷ 선택 회원 수")
            if counts.get("확인 불가", 0) == 0:
                counts = counts.drop("확인 불가")
            render_interval_counts(counts, vertical=var == "secs_14d_sum", compact=True)
    else:
        st.info("고정 구간을 설정한 변수가 없습니다.")

with reference_col, core.card("patterns_signals"):
    core.title(f"{who} 회원의 주요 예측 신호", f"선택 회원 {len(X):,}명 · 모델 예측을 높인 평균 기여 순위")
    if X.empty:
        st.info("선택한 대상에 회원이 없습니다.")
    else:
        contributions = positive_contributions(D["data"], D["name"], who)
        render_prediction_signals(contributions.loc[X.index])
core.gap()

# ── 이탈자의 청취 행동 ──
listening_members = X
st.html(f'<div aria-hidden="true" style="height:4px;background:{core.BRAND};border-radius:4px"></div>')
st.subheader(f"{who} 회원의 청취 행동")
st.caption(f"선택 회원 {len(listening_members):,}명 기준")
if listening_members.empty:
    st.info("선택한 대상에 회원이 없습니다.")
else:
    gap_col, trend_col = st.columns(2)
    with gap_col, core.card("churn_gap"):
        if gap:
            order = ["0~6일", "7~14일", "15~29일", "30일 이상"]
            groups = pd.cut(listening_members[gap], [-1, 6, 14, 29, np.inf], labels=order).astype("object")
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
            groups, order = listening_change_groups(listening_members[listen], listening_members[trend])
            if groups.isna().any():
                order.append("확인 불가")
            churn_share_chart(groups.fillna("확인 불가"), order, "14일 청취량 변화",
                              "최근 14일과 직전 14일의 총 청취 시간 비교")
        else:
            st.info("14일 청취량 변화 데이터가 없습니다.")
    st.html(
        '<div class="note" style="text-align:center">'
        '막대 비중 = 해당 구간의 회원 수 ÷ 선택 회원 수'
        '</div>'
    )
core.gap()

# ── 조건별 예측 지표 ──
def condition_rows(features, scores):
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
        result = scores.loc[matches(features[column])]
        rows.append({
            "비교 조건": label,
            "대상 회원": len(result),
            "평균 이탈 예측 확률": f"{result.mean():.1%}" if len(result) else "—",
            "예상 이탈 인원": f"{result.sum():,.1f}",
        })
    return rows


with core.card("hyp"):
    hyp_heading = st.container()
    hyp_group = st.segmented_control("대상 회원", member_groups, default="고·중위험",
                                     key="patterns_hypothesis_cohort", width="stretch") or "고·중위험"
    hyp_mask = cohort_mask(all_features, tiers, auto, hyp_group)
    denominator_label = "자동갱신 OFF 전체 회원" if hyp_group == "자동갱신 OFF" else "고·중위험 회원 전체"
    hyp_X = all_features.loc[hyp_mask]
    denominator = len(hyp_X)
    with hyp_heading:
        core.title("조건별 예측 지표", f"{denominator_label} {denominator:,}명 기준")
    if hyp_X.empty:
        st.info("해당 대상에 포함되는 회원이 없습니다.")
    else:
        rows = condition_rows(hyp_X, probabilities.loc[hyp_X.index])
        if rows:
            table = pd.DataFrame(rows)
            st.dataframe(table, hide_index=True, width="stretch")
            st.caption("예상 이탈 인원은 조건에 해당하는 회원의 예측 확률 합계입니다. 조건은 서로 겹칠 수 있습니다.")
        else:
            st.info("비교 조건에 사용할 데이터가 없습니다.")
