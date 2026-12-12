"""전체 회원 예측값을 기준으로 누적 예상 이탈 비중을 계산하고 표시한다."""

import altair as alt
import pandas as pd
import streamlit as st

TIERS = ["고위험", "중위험", "저위험"]
FILLS = {"고위험": "#cb415b", "중위험": "#dfa02c", "저위험": "#d3dae2"}
INKS = {"고위험": "#bb314f", "중위험": "#986000", "저위험": "#192330"}


def tier_summary(probabilities, tiers):
    scored = pd.DataFrame({"score": probabilities, "tier": tiers})
    results = (scored.groupby("tier")["score"].agg(members="size", expected="sum")
               .reindex(TIERS, fill_value=0))
    return scored, results


def capture_curve(scored, results):
    """동률은 함께 집계해 곡선과 등급 기준점이 같은 회원을 가리키도록 한다."""
    grouped = scored.groupby("score", sort=True)["score"].agg(members="size", expected="sum").iloc[::-1]
    gain = pd.concat([pd.DataFrame({"members": [0], "expected": [0]}), grouped.cumsum()],
                     ignore_index=True)
    points = results.cumsum().iloc[:2].copy()
    points["tier"] = points.index
    return gain, points


def render_gain(gain, points, total, total_expected):
    if not total or not total_expected:
        st.info("예상 이탈 비중 곡선을 표시할 예측값이 없습니다.")
        return

    data = gain.copy()
    data["reach"] = data["members"] / total
    data["capture"] = data["expected"] / total_expected
    markers = points.copy()
    markers["reach"] = markers["members"] / total
    markers["capture"] = markers["expected"] / total_expected
    sample = data.iloc[::max(1, len(data) // 350)]
    line_data = (pd.concat([sample, data.tail(1), markers[data.columns]], ignore_index=True)
                 .drop_duplicates("reach").sort_values("reach"))
    baseline = pd.DataFrame({"reach": [0, 1], "capture": [0, 1]})
    x = alt.X("reach:Q", title="위험 순으로 점검한 회원 비율", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format=".0%", values=[0, .25, .5, .75, 1], grid=False))
    y = alt.Y("capture:Q", title=None, scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format=".0%", values=[0, .25, .5, .75, 1], gridColor="#e5ebf0"))
    random = alt.Chart(baseline).mark_line(color="#8294a6", strokeDash=[4, 4]).encode(x=x, y=y)
    curve = alt.Chart(line_data).mark_line(color="#2d68a4", strokeWidth=2.6).encode(
        x=x, y=y, tooltip=[alt.Tooltip("reach:Q", title="점검 비율", format=".1%"),
                           alt.Tooltip("capture:Q", title="예상 이탈 비중", format=".1%")])
    markers = markers.loc[markers["members"].gt(0)].reset_index(drop=True)
    markers["annotation"] = [f"{row.tier}까지 · {row.capture:.1%}" for row in markers.itertuples()]
    marker_color = alt.Color("tier:N", legend=None, scale=alt.Scale(
        domain=TIERS[:2], range=[FILLS[tier] for tier in TIERS[:2]]))
    boundary = alt.Chart(markers).mark_point(filled=True, size=105, stroke="white", strokeWidth=1.5).encode(
        x=x, y=y, color=marker_color,
        tooltip=[alt.Tooltip("tier:N", title="포함 단계"), alt.Tooltip("members:Q", title="누적 점검 인원", format=","),
                 alt.Tooltip("expected:Q", title="누적 예상 이탈 인원", format=",.0f"),
                 alt.Tooltip("capture:Q", title="누적 예상 이탈 비중", format=".1%")])
    annotations = alt.Chart(markers).mark_text(align="left", dx=10, dy=10, fontWeight=600, clip=True).encode(
        x=x, y=y, color=alt.Color("tier:N", legend=None, scale=alt.Scale(
            domain=TIERS[:2], range=[INKS[tier] for tier in TIERS[:2]])), text="annotation:N"
    )
    band = pd.DataFrame({"start": [0], "end": [points.iloc[-1]["members"] / total]})
    shade = alt.Chart(band).mark_rect(color="#edf3f8").encode(x="start:Q", x2="end:Q")
    st.altair_chart((shade + random + curve + boundary + annotations).resolve_scale(color="independent")
                    .properties(height=245).configure_view(stroke=None),
                    width="stretch", alt="전체 회원을 위험 순으로 점검할 때의 누적 예상 이탈 비중과 무작위 점검 기준")
    labels = "".join(
        f'<span><i class="overview-dot" style="--dot:{FILLS[tier]}" aria-hidden="true"></i>'
        f'{tier}까지 · {row.reach:.1%} 점검 → 예상 이탈의 {row.capture:.1%}</span>'
        for tier, row in points.assign(reach=points["members"] / total,
                                       capture=points["expected"] / total_expected).iterrows()
    )
    st.html(
        "<style>.overview-chart-steps {display:flex; flex-wrap:wrap; gap:.35rem .8rem; margin-top:.25rem;"
        "font-size:.78rem; color:#394858}"
        ".overview-chart-steps span {display:inline-flex; align-items:center; gap:.3rem}"
        ".overview-chart-steps i {display:inline-block; background:var(--dot); width:.58rem; height:.58rem;"
        "border-radius:.2rem; flex:none}</style>"
        f'<div class="overview-chart-steps">{labels}<span>회색 점선 · 무작위 점검</span></div>'
    )
