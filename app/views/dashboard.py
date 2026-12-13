"""01 이탈 현황 대시보드 — 60-30-10 컬러 위계 및 시선 흐름을 적용한 이탈 현황 요약."""
import streamlit as st
from app import core, gain_chart

TIERS = gain_chart.TIERS
# UI/UX 컬러 규칙: 개입 대상(고·중위험)만 유채색(RED·AMBER), 정상/기준(저위험)은 차분한 그레이
TIER_COLOR = {
    "고위험": core.RED,
    "중위험": core.AMBER,
    "저위험": core.GRAY,
    "연락 대상 합계": core.NAVY,
}
SPLIT_BAR_COLOR = {
    "고위험": core.RED,
    "중위험": core.AMBER,
    "저위험": "#CBD5E1",  # 85.2% 차지하는 정상군은 연한 슬레이트 그레이로 눌러주어 고·중위험만 부각
}
ACTIONS = {"고위험": "쿠폰·만료 알림 우선", "중위험": "앱 푸시·맞춤 추천", "저위험": "정기 모니터링"}

CSS = f"""
<style>
.overview-alert {{
    background: {core.SOFT[core.CYAN]}; border: 1px solid {core.BORDER[core.CYAN]};
    border-left: 4px solid {core.CYAN}; border-radius: 10px;
    padding: .95rem 2.2rem .95rem 1.25rem; display: flex; justify-content: space-between; align-items: center; gap: 1.5rem;
}}
.overview-alert .t {{color: {core.INK}; font-size: .8rem; font-weight: 700; margin-bottom: .22rem; display: block;}}
.overview-alert h2 {{color: {core.NAVY}; font-size: 1.06rem; font-weight: 700; line-height: 1.4; margin: 0 0 .22rem; padding: 0;}}
.overview-alert p {{color: #475569; font-size: .83rem; margin: 0;}}
.overview-alert b.num {{color: {core.NAVY}; font-weight: 800;}}
.overview-alert strong.focal {{color: {core.ink(core.RED)}; font-weight: 800;}}
.overview-lift {{flex: none; text-align: right; padding: 0 .6rem 0 1.6rem; border-left: 1px solid {core.BORDER[core.CYAN]};}}
.overview-lift strong {{display: block; font-size: 1.85rem; font-weight: 800; color: {core.NAVY}; line-height: 1.1;}}
.overview-lift small {{display: block; margin-top: .25rem; font-size: .77rem; color: {core.GRAY};}}

.overview-split {{display: flex; overflow: hidden; border-radius: 6px; height: 1.05rem; margin: .45rem 0 .65rem; background: #F1F5F9;}}
.overview-split span {{box-sizing: border-box; background: var(--dot);}}
.overview-legend {{display: flex; flex-wrap: wrap; column-gap: 1.1rem; row-gap: .35rem; color: {core.NAVY}; font-size: .82rem; font-weight: 600;}}
.overview-legend span {{display: inline-flex; align-items: center; gap: .38rem; white-space: nowrap;}}
.overview-dot {{display: inline-block; background: var(--dot); width: 9px; height: 9px; border-radius: 2px; flex: none;}}

.overview-table {{border-collapse: collapse; width: 100%; margin-top: .95rem; color: {core.NAVY}; font-size: .83rem;}}
.overview-table th, .overview-table td {{padding: .58rem .45rem; text-align: left; border-bottom: 1px solid #F1F5F9; vertical-align: middle;}}
.overview-table thead th {{border-bottom: 1px solid #E2E8F0; color: {core.GRAY}; font-weight: 600; font-size: .79rem; white-space: nowrap;}}
.overview-table td.nowrap {{white-space: nowrap;}}
.overview-table td.num {{white-space: nowrap; text-align: right; font-weight: 700; color: {core.NAVY}; font-variant-numeric: tabular-nums;}}
.overview-table th.num {{text-align: right;}}
.overview-table tbody tr:last-child td {{border-bottom: none;}}
.overview-table-note {{margin: .65rem 0 0; font-size: .76rem; color: {core.GRAY};}}

.st-key-card_overview_gain {{position: relative;}}
.st-key-card_overview_gain .st-key-overview_gain_help {{
    position: absolute; top: .95rem; right: 1.15rem; width: max-content; z-index: 2;
}}
@media(max-width: 640px) {{
    .overview-alert {{flex-direction: column; align-items: flex-start; padding: .95rem 1.25rem;}}
    .overview-lift {{text-align: left; padding-left: 0; border-left: none;}}
}}
</style>
"""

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

# ── 헤더 ──
core.header(
    "이탈 현황",
    "이탈 현황 요약",
    f"예측 대상 {total_members:,}명 · 모델 예측 기반 3등급 분류 및 우선 관리 대상 집중도",
)

# ── 1단: 시선 초점(Focal Point)을 핵심 비율(75.7%)과 사이드바 딥 네이비 효율(5.1배)로 분리 ──
if total_expected and contact_count:
    st.html(
        '<div class="overview-alert"><div>'
        '<span class="t">ℹ️ 우선 관리 대상 집중도 요약</span>'
        f'<h2>고·중위험 <b class="num">{contact_count:,}명</b>에 전체 예상 이탈의 '
        f'<strong class="focal">{capture_rate:.1%}</strong>가 집중되어 있습니다</h2>'
        f'<p>전체 회원의 {reach:.1%} · 우선 관리 대상 예상 이탈 인원 약 {expected_in_scope:,.0f}명 (전체 예상 이탈 약 {total_expected:,.0f}명 중)</p></div>'
        f'<div class="overview-lift"><strong>{lift:.1f}배</strong><small>무작위 선택 대비 포착 효율</small>'
        '</div></div>'
    )

# ── 2단: KPI 4개 (고·중위험만 컬러 강조, 저위험은 무채색 그레이로 시선 정돈) ──
k = st.columns(4)
for idx, tier in enumerate(TIERS):
    with k[idx]:
        core.kpi(
            tier,
            f"{int(members[tier]):,}명",
            f"전체의 {shares[tier]:.1%} · {ACTIONS[tier]}",
            TIER_COLOR[tier],
        )
with k[3]:
    core.kpi(
        "연락 대상 합계",
        f"{contact_count:,}명",
        f"전체의 {contact_count / total_members:.1%} · 고위험 + 중위험",
        TIER_COLOR["연락 대상 합계"],
    )

# ── 3단: 좌측(위험 등급 비율) + 우측(예상 이탈 비중 곡선) ──
left, right = st.columns([1.02, 0.98])

with left, core.card("overview_split"):
    core.head("위험 등급 비율", f"전체 {total_members:,}명 · 고위험 + 중위험 + 저위험 분포")
    segments = "".join(f'<span style="--dot:{SPLIT_BAR_COLOR[tier]};width:{shares[tier]:.6%}"></span>' for tier in TIERS)
    legend = "".join(
        f'<span><i class="overview-dot" style="--dot:{SPLIT_BAR_COLOR[tier]}" aria-hidden="true"></i>{tier} {shares[tier]:.1%}</span>'
        for tier in TIERS
    )
    criteria = {
        "고위험": "<strong>핵심 집중형</strong> · 최우선 점검",
        "중위험": "<strong>균형 대응형</strong> · 선제 점검",
        "저위험": "<strong>일반 모니터링</strong> · 범위 밖",
    }
    rows = []
    for tier in TIERS:
        group = results.loc[tier]
        model_rate = f"{group.expected / group.members:.1%}" if group.members else "해당 없음"
        rows.append(
            f'<tr><td class="nowrap">{core.badge(tier, TIER_COLOR[tier])}</td>'
            f'<td class="nowrap">{criteria[tier]}</td>'
            f'<td class="num">{model_rate}</td>'
            f'<td class="nowrap">{ACTIONS[tier]}</td></tr>'
        )
    st.html(
        f'<div class="overview-split" aria-hidden="true">{segments}</div>'
        f'<div class="overview-legend">{legend}</div>'
        '<table class="overview-table" aria-label="위험 등급 기준과 대응"><thead><tr>'
        '<th scope="col">등급</th><th scope="col">점검 기준</th><th scope="col" class="num">평균 확률</th>'
        f'<th scope="col">대응 방향</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
        '<p class="overview-table-note">평균 확률 = 등급별 회원 예측 확률 평균 · 예상 이탈 인원은 확률 합계 추정값</p>'
    )

with right, core.card("overview_gain"):
    core.head("예상 이탈 비중 곡선", f"위험 순으로 점검 범위를 넓힐 때의 누적 예상 이탈 비중 · 전체 {total_members:,}명")
    with st.popover("지표 설명", key="overview_gain_help"):
        st.markdown(
            f"- **가로축 · 점검 비율** = 점검 대상으로 고른 인원 ÷ 전체 회원 {total_members:,}명\n"
            f"- **세로축 · 예상 이탈 비중** = 대상의 예측 확률 합계 ÷ 전체 예측 확률 합계(약 {total_expected:,.0f}명)\n"
            "- **색 점** · 고위험만 점검한 결과와 중위험까지 넓힌 누적 결과\n"
            "- **회색 점선** · 같은 인원을 무작위로 고를 때 기대되는 예상 이탈 비중. "
            f"전체의 {reach:.1%}를 무작위로 고르면 전체 예상 이탈의 평균 {reach:.1%}가 포함됩니다."
        )
    gain_chart.render_gain(gain, points, total_members, total_expected)