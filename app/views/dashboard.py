"""전체 회원의 위험 등급과 예측 확률 기반 점검 범위 요약."""

import streamlit as st

from app import core, gain_chart

TIERS = gain_chart.TIERS
FILLS = {**gain_chart.FILLS, "연락 대상 합계": "#2d68a4"}
INKS = {**gain_chart.INKS, "연락 대상 합계": "#225d98"}
ACTIONS = {"고위험": "할인 쿠폰 검토", "중위험": "푸시 · 메일 검토", "저위험": "정기 모니터링"}
CSS = """
<style>
.stMain:has(.st-key-churn_overview) {background:#f4f7f9}
.block-container:has(.st-key-churn_overview) {max-width:1500px; padding-top:3.4rem}
.stApp:has(.st-key-churn_overview) .st-key-nav_on a {
    border-left:3px solid #225d98; border-radius:0 6px 6px 0; background:#e6f0f8
}
.st-key-churn_overview {--overview-ink:#192330; --overview-muted:#526172; --overview-blue:#225d98}
.overview-crumb, .overview-subtitle, .overview-panel p {color:var(--overview-muted)}
.overview-crumb {font-size:.88rem}
.overview-header h1 {font-size:clamp(1.9rem,3vw,2.65rem); line-height:1.18; padding:0; margin:.95rem 0 .55rem}
.overview-header h1, .overview-panel h2 {color:var(--overview-ink)}
.overview-subtitle {margin:0; line-height:1.6}
.overview-next {color:var(--overview-blue); font-weight:600}
.overview-hero {display:flex; justify-content:space-between; align-items:center; gap:1rem;
    padding:1.35rem 1.5rem; background:#e8f3fb; border:1px solid #b7dbee; border-radius:13px}
.overview-hero h2 {color:#102c48; font-size:clamp(1.03rem,1.75vw,1.55rem); line-height:1.45; margin:0 0 .35rem; padding:0}
.overview-hero p {color:#425367; font-size:.86rem; margin:0}
.overview-hero strong {color:#1d66a9}
.overview-lift {flex:none; text-align:right}
.overview-lift strong {display:block; font-size:clamp(1.7rem,3vw,2.5rem); line-height:1.2}
.overview-lift small {display:block; margin-top:.35rem; color:var(--overview-muted)}
.overview-metrics {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.85rem}
.overview-metric {background:#fff; border:1px solid #e5ebf0; border-radius:13px; padding:1.15rem;
    display:flex; flex-direction:column; min-width:0}
.overview-metric h2 {display:flex; align-items:center; gap:.4rem; color:#394858;
    font-size:.95rem; font-weight:600; margin:0; padding:0}
.overview-dot {display:inline-block; background:var(--dot); width:.58rem; height:.58rem; border-radius:.2rem; flex:none}
.overview-metric strong {font-size:clamp(1.45rem,2.7vw,2.6rem); line-height:1.15; margin:.85rem 0 .65rem; color:var(--metric)}
.overview-metric p {margin:0; font-size:.8rem; color:var(--overview-muted); line-height:1.55}
.st-key-overview_actions button {border-radius:8px; padding:.5rem 1.15rem; min-height:44px}
.st-key-overview_list button {background:#2d68a4; border-color:#2d68a4; color:#fff}
.st-key-overview_list button:hover {background:#225d98; border-color:#225d98; color:#fff}
.st-key-card_overview_split, .st-key-card_overview_gain {padding:1.25rem 1.35rem; border:1px solid #e5ebf0;
    border-radius:13px; box-shadow:none}
.st-key-card_overview_split:hover, .st-key-card_overview_gain:hover {transform:none; box-shadow:none}
.overview-panel h2 {font-size:1.22rem; margin:0 0 .35rem; padding:0}
.overview-panel p {font-size:.86rem; margin:0}
.overview-split {display:flex; overflow:hidden; border-radius:6px; height:1.65rem; margin:1rem 0 .7rem}
.overview-split span {box-sizing:border-box; background:var(--dot)}
.overview-legend {display:flex; flex-wrap:wrap; column-gap:.9rem; row-gap:.35rem; color:#394858; font-size:.83rem}
.overview-legend span {display:inline-flex; align-items:center; gap:.3rem}
.overview-table {border-collapse:collapse; width:100%; margin-top:1.3rem; color:var(--overview-ink); font-size:.82rem}
.overview-table th,.overview-table td {padding:.55rem .25rem; text-align:left; border-bottom:1px solid #e5ebf0; vertical-align:top}
.overview-table thead th {border-bottom-color:#344759; color:var(--overview-muted)}
.overview-table tbody th {font-weight:600}
.overview-panel .overview-table-note {margin-top:.7rem; font-size:.77rem}
.st-key-card_overview_gain {position:relative}
.st-key-card_overview_gain .st-key-overview_gain_help {
    position:absolute; top:.75rem; right:1rem; width:max-content; z-index:2
}
.overview-gain-heading h2 {padding-right:6rem}
@media(max-width:1050px) {.overview-metrics {grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:560px) {
    .overview-hero {flex-direction:column; align-items:flex-start; padding:1rem}
    .overview-lift {text-align:left}
    .overview-metric {padding:.8rem}
    .overview-table {font-size:.75rem}
}
</style>
"""


def metric_html(label, number, share, detail):
    return (f'<article class="overview-metric" style="--metric:{INKS[label]}">'
            f'<h2><i class="overview-dot" style="--dot:{FILLS[label]}" aria-hidden="true"></i>{label}</h2>'
            f'<strong>{number:,}명</strong><p>{share}<br>{detail}</p></article>')


data = core.get()
pages = st.session_state["pages"]
if st.query_params.get("msno"):
    st.switch_page(pages["회원 상세 진단"])

_, probabilities, tiers = core.prediction_population(data["data"], data["name"])
scored, results = gain_chart.tier_summary(probabilities, tiers)
members = results["members"]
total_members = len(scored)
shares = members / total_members
contact_count = int(members.iloc[:2].sum())
gain, points = gain_chart.capture_curve(scored, results)
total_expected = float(probabilities.sum())
expected_in_scope = float(points.iloc[-1]["expected"])
reach = contact_count / total_members
capture_rate = expected_in_scope / total_expected if total_expected else 0
lift = capture_rate / reach if reach else 0

st.html(CSS)
with st.container(key="churn_overview"):
    st.html(
        '<header class="overview-header"><div class="overview-crumb">01 이탈 현황 대시보드 / 이탈 현황</div>'
        '<h1>이탈 현황 요약</h1>'
        f'<p class="overview-subtitle">전체 회원 {total_members:,}명 · 기존 모델 기준 3등급 · '
        '<span class="overview-next">다음 단계 · 이탈 위험 회원 관리</span></p></header>'
    )
    if total_expected and contact_count:
        with st.container(gap="xsmall"):
            with st.container(horizontal=True, horizontal_alignment="right"):
                with st.popover("지표 설명", key="overview_metric_help"):
                    st.markdown(
                        f"1. **점검 대상** · 전체 {total_members:,}명 중 고·중위험으로 예측된 "
                        f"{contact_count:,}명(**{reach:.1%}**)입니다.\n"
                        f"2. **예상 이탈 인원** · 대상 회원의 이탈 예측 확률을 더하면 약 {expected_in_scope:,.0f}명입니다.\n"
                        f"3. **예상 이탈 비중** · 대상의 확률 합계 ÷ 전체 회원의 확률 합계 = **{capture_rate:.1%}**입니다."
                    )
            st.html(
                '<section class="overview-hero"><div>'
                f'<h2>고·중위험 <strong>{contact_count:,}명</strong>에 전체 예상 이탈의 '
                f'<strong>{capture_rate:.1%}</strong>가 집중돼 있어요</h2>'
                f'<p>전체 회원의 {reach:.1%} · 점검 대상의 예상 이탈 인원 약 {expected_in_scope:,.0f}명</p></div>'
                f'<div class="overview-lift"><strong>{lift:.1f}배</strong><small>무작위 선택 대비 예상 이탈 비중</small>'
                '</div></section>'
            )
    cards = "".join(metric_html(tier, members[tier], f"전체 회원의 {shares[tier]:.1%}", ACTIONS[tier]) for tier in TIERS)
    cards += metric_html("연락 대상 합계", contact_count, f"전체 회원의 {contact_count / total_members:.1%}", "고위험 + 중위험")
    st.html(f'<div class="overview-metrics">{cards}</div>')
    with st.container(horizontal=True, key="overview_actions"):
        if st.button("위험 회원 목록", type="primary", key="overview_list"):
            st.switch_page(pages["위험 회원 목록"])
        if st.button("리텐션 액션", key="overview_action"):
            st.switch_page(pages["리텐션 액션"])

    left, right = st.columns([.94, 1.08])
    with left, core.card("overview_split"):
        segments = "".join(f'<span style="--dot:{FILLS[tier]};width:{shares[tier]:.6%}"></span>' for tier in TIERS)
        legend = "".join(
            f'<span><i class="overview-dot" style="--dot:{FILLS[tier]}" aria-hidden="true"></i>{tier} {shares[tier]:.1%}</span>'
            for tier in TIERS
        )
        criteria = {
            "고위험": "<strong>핵심 집중형</strong><br>모델이 우선 점검 대상으로 분류",
            "중위험": "<strong>균형 대응형</strong><br>고위험과 함께 점검할 대상",
            "저위험": "<strong>일반 모니터링</strong><br>기본 점검 범위 밖",
        }
        rows = []
        for tier in TIERS:
            group = results.loc[tier]
            model_rate = f"{group.expected / group.members:.1%}" if group.members else "해당 없음"
            rows.append(f'<tr><th scope="row">{tier}</th><td>{criteria[tier]}</td>'
                        f'<td>{model_rate}</td><td>{ACTIONS[tier]}</td></tr>')
        st.html(
            f'<section class="overview-panel"><h2>위험 등급 비율</h2><p>전체 {total_members:,}명 · 고위험 + 중위험 + 저위험</p>'
            f'<div class="overview-split" aria-hidden="true">{segments}</div><div class="overview-legend">{legend}</div>'
            '<table class="overview-table" aria-label="위험 등급 기준과 대응"><thead><tr>'
            '<th scope="col">등급</th><th scope="col">점검 기준</th><th scope="col">평균 이탈 예측 확률</th>'
            f'<th scope="col">대응 예시</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
            '<p class="overview-table-note">평균 이탈 예측 확률 = 해당 등급의 회원별 예측 확률 평균</p></section>'
        )
    with right, core.card("overview_gain"):
        st.html('<section class="overview-panel overview-gain-heading"><h2>예상 이탈 비중 곡선</h2>'
                f'<p>위험 순으로 점검 범위를 넓힐 때의 누적 예상 이탈 비중 · 전체 회원 {total_members:,}명</p></section>')
        with st.popover("지표 설명", key="overview_gain_help"):
            st.markdown(
                f"- **가로축 · 점검 비율** = 점검 대상으로 고른 인원 ÷ 전체 회원 {total_members:,}명\n"
                f"- **세로축 · 예상 이탈 비중** = 대상의 예측 확률 합계 ÷ 전체 예측 확률 합계(약 {total_expected:,.0f}명)\n"
                "- **색 점** · 고위험만 점검한 결과와 중위험까지 넓힌 누적 결과\n"
                "- **회색 점선** · 같은 인원을 무작위로 고를 때 기대되는 예상 이탈 비중. "
                f"전체의 {reach:.1%}를 무작위로 고르면 전체 예상 이탈의 평균 {reach:.1%}가 포함됩니다."
            )
        gain_chart.render_gain(gain, points, total_members, total_expected)
    st.caption("예상 이탈 인원은 회원별 예측 확률을 더한 추정값입니다.")
