"""캠페인 예산: 위험 높은 순 상위 몇 %에게 보낼지 · 1명당 비용 · 돌아오는 비율 · 월 요금 → 대상 수 · 적중률 · 커버율 · 예상 순이익 (test 회원 기준)
순이익 = 대상 중 실제 이탈 예정자 × 돌아오는 비율 × 월 요금 × 유지 개월 − 대상 수 × 1명당 비용   (돌아오는 비율·유지 개월은 A/B 전 가정값)
대응 수단별 추천 범위 = 그 비용에서 순이익이 가장 큰 상위 %
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from app import core

D = core.get()
y_all, p_all = D["y_te"], D["p_te"]
T_all = pd.Series(core.tier(D, p_all.values), index=p_all.index)
SCOPE = {"전체": ("고위험", "중위험", "저위험"), "고·중위험": ("고위험", "중위험"), "고위험": ("고위험",), "중위험": ("중위험",)}
paid = core.col(D["X_te"], "last_paid")  # 월 요금: 마지막 결제액 또는 하루 요금 × 30
fee0 = (float(D["X_te"][paid].median()) if paid else
        float(D["X_te"]["daily_plan_price"].median() * 30) if "daily_plan_price" in D["X_te"] else 149.0)


if "camp_rec" not in st.session_state:
    st.session_state["camp_rec"] = 20

# ── 상단 헤더 + [이 조건으로 액션 생성] 연동 버튼 ──
h1, h2 = st.columns([4, 1.25], vertical_alignment="bottom")
with h1:
    core.header("캠페인 예산", "캠페인 범위 · 예산 시뮬레이션", "발송 범위 · 1명당 비용 · 회복률(가정) → 예상 순이익")

with core.controls("camp", "캠페인 조건"):
    scope = st.segmented_control("대상 위험도", list(SCOPE), default="전체") or "전체"
    m = T_all.isin(SCOPE[scope])
    y, p = y_all[m], p_all[m]
    if p.empty:
        st.info(f"{scope} 회원 없음")
        st.stop()
    order = np.argsort(-p.values)  # 위험 높은 순 누적: k명에게 보내면 그중 실제 이탈자 수 = hit[k-1]
    hit = np.cumsum(y.values[order])
    N, NY = len(p), int(y_all.sum())  # 커버율 분모 = test 전체 이탈자
    mid_pct = float(np.clip(round((p >= D["mid"]).mean() * 100), 1, 100))
    b = st.columns([1.4, 1.1, 1.4, 1, 1.1], vertical_alignment="bottom")
    pct = b[0].slider(
        "타겟 범위 (상위 %)", 1.0, 100.0, mid_pct, 0.5, format="%.1f%%",
        help=(
            "**발송 대상 선정 범위 (이탈 위험 높은 순)**\n\n"
            f"- **기본값 ({mid_pct:.1f}%):** 중위험 이상 회원 비율\n"
            "- **좁게 설정:** 적중률↑ · 비용↓ (고위험 집중)\n"
            "- **넓게 설정:** 커버율↑ · 비용↑ (광범위 방어)"
        ),
    )
    cost = b[1].slider(
        "1명당 비용 (NT$)", 0, 200, 5, 5,
        help=(
            "**회원 1명당 평균 발송·혜택 비용**\n\n"
            "- **앱 푸시:** NT$0 (무료)\n"
            "- **카카오 알림톡:** NT$3\n"
            "- **문자(SMS/LMS):** NT$4\n"
            "- **이메일:** NT$5\n"
            f"- **1개월 무료/할인 쿠폰:** 약 NT${fee0:,.0f} (KKBOX 표준 1개월 요금 상당)"
        ),
    )
    rec_pct = b[2].slider(
        "예상 회복률 (%)", 0, 100, 20, 5, format="%d%%",
        help=(
            "**캠페인 반응 후 구독 유지 비율 (A/B 실측 전 가정치)**\n\n"
            "- **보수적 (15%):** 혜택 없는 단순 리마인드\n"
            "- **기본값 (20%):** 리텐션 액션 기대 가치 산출 기준\n"
            "- **낙관적 (30%):** 1개월 할인 쿠폰 등 유료 혜택 결합 시"
        ),
    )
    rec = rec_pct / 100
    fee = b[3].number_input(
        "월 요금 (NT$)", 0.0, 2000.0, fee0, 10.0,
        help=(
            "**방어 성공 시 월 구독 매출 (KKBOX 대만 요금제 기준)**\n\n"
            f"- **초기값:** KKBOX 개인 표준 월정액(**NT${fee0:,.0f}**)\n"
            "- **KKBOX 요금제 참고:** 학생 플랜 약 NT$100 · 개인 표준 NT$149 · 무손실(Hi-Fi) NT$299"
        ),
    )
    months = b[4].slider(
        "예상 유지 개월", 1, 12, 6,
        help=(
            "**방어 후 평균 구독 유지 기간**\n\n"
            "- **기본값 (6개월):** 반년 유지 기준\n"
            "- **길게 설정:** 회원 1명당 예상 순이익↑"
        ),
    )
def sim(k, cost=cost):
    """상위 k명에게 보낼 때 → (대상, 적중률, 커버율, 순이익)"""
    k = min(max(int(k), 1), N)
    tp = int(hit[k - 1])
    return k, tp / k, tp / max(NY, 1), tp * rec * fee * months - k * cost


n, prec, cover, net = sim(N * pct / 100)
money = lambda v: (f"{'+' if v >= 0 else '−'}NT${abs(v) / 1e6:.2f}M" if abs(v) >= 1e5 else f"{'+' if v >= 0 else '−'}NT${abs(v):,.0f}")
money_full = lambda v: f"{'+' if v >= 0 else '−'}NT${abs(v):,.0f}"

with h2:
    if st.button("이 조건으로 액션 생성 →", type="primary", use_container_width=True):
        st.session_state["camp_preset"] = {"pct": pct, "cost": cost, "rec": rec, "fee": fee, "months": months}
        st.switch_page("views/action.py")

core.gap()
k = st.columns(4)
with k[0]:
    core.kpi("발송 대상", f"{n:,}명", f"{scope} {N:,}명 중 상위 {pct:.1f}%")
with k[1]:
    core.kpi("적중률", f"{prec:.0%}", "발송 대상 중 실제 이탈 예정자", core.CYAN)
with k[2]:
    core.kpi("이탈자 커버", f"{cover:.0%}", f"전체 이탈 예정자 {NY:,}명 중 발송 대상", core.CYAN)
with k[3]:
    core.kpi("예상 순이익", money(net), f"회복 회원 × NT${fee:,.0f} × {months}개월 − 비용", core.GREEN if net >= 0 else core.RED)

st.markdown('<div style="height: 0.9rem;"></div>', unsafe_allow_html=True)

# ── 하단 2열 분석 카드: 예시 시안 디자인 그대로 구현 ──
grid = np.arange(0.5, 100.5, 0.5)
G = pd.DataFrame([dict(zip(["n", "적중률", "이탈자 커버", "순이익"], sim(N * g / 100))) | {"범위": g} for g in grid])
best = G.loc[G["순이익"].idxmax()]
best_df = pd.DataFrame([{
    "범위": float(best["범위"]),
    "순이익": float(best["순이익"]),
    "label": f"최대: 상위 {best['범위']:.1f}% ({money(best['순이익'])})"
}])

c1, c2 = st.columns([1.22, 1])

# 1) 왼쪽 카드: 범위별 예상 순이익 (시안 스타일 인라인 범례 + 기준선 + 피크 마커)
with c1, core.card("net"):
    core.title("범위별 예상 순이익", f"최대 상위 {best['범위']:.1f}% · {int(best['n']):,}명 · {money(best['순이익'])}")

    y_min = min(0.0, float(G["순이익"].min()) * 1.1)
    y_max = max(float(best["순이익"]) * 1.22, 10000.0)

    base = alt.Chart(G).encode(
        x=alt.X("범위:Q", title="발송 범위 (이탈 확률 상위 %)", scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(grid=False, domainColor="#CBD5E1", tickColor="#CBD5E1")),
        y=alt.Y("순이익:Q", title="순이익 (NT$)", axis=alt.Axis(format="~s", gridColor="#F1F5F9", domain=False),
                scale=alt.Scale(domain=[y_min, y_max]))
    )

    line = base.mark_line(strokeWidth=2.6, color="#0097B2").encode(
        tooltip=[
            alt.Tooltip("범위:Q", title="발송 범위 (%)", format=".1f"),
            alt.Tooltip("n:Q", title="발송 대상 (명)", format=","),
            alt.Tooltip("적중률:Q", title="적중률", format=".1%"),
            alt.Tooltip("순이익:Q", title="예상 순이익 (NT$)", format=",.0f"),
        ]
    )

    # 손익분기점 (y = 0) 회색 점선 + 우측 라벨
    zero_df = pd.DataFrame({"y": [0], "x_lbl": [99], "txt": ["손익분기점 (NT$0)"]})
    zero_rule = alt.Chart(zero_df).mark_rule(strokeDash=[4, 4], color="#94A3B8", strokeWidth=1.2).encode(y="y:Q")
    zero_txt = alt.Chart(zero_df).mark_text(align="right", dy=-7, fontSize=11, color="#94A3B8").encode(
        x="x_lbl:Q", y="y:Q", text="txt:N"
    )

    # 현재 설정 범위 (회색 세로 점선 + 하단 라벨)
    now_df = pd.DataFrame({"x": [pct], "y_lbl": [y_min + (y_max - y_min) * 0.05], "txt": [f"현재 설정 ({pct:.1f}%)"]})
    now_rule = alt.Chart(now_df).mark_rule(strokeDash=[4, 3], color="#64748B", strokeWidth=1.6).encode(x="x:Q")
    now_txt = alt.Chart(now_df).mark_text(align="right", dx=-6, fontSize=11, fontWeight="bold", color="#475569").encode(
        x="x:Q", y="y_lbl:Q", text="txt:N"
    )

    # 순이익 최대 범위 (초록 세로 점선 + 초록 점 + 상단 콜아웃)
    peak_rule = alt.Chart(best_df).mark_rule(strokeDash=[3, 3], color="#10B981", strokeWidth=1.6).encode(x="범위:Q")
    peak_pt = alt.Chart(best_df).mark_point(size=140, filled=True, color="#10B981", stroke="#FFFFFF", strokeWidth=2.5).encode(
        x="범위:Q", y="순이익:Q"
    )
    peak_txt = alt.Chart(best_df).mark_text(
        align="left" if best["범위"] < 60 else "right",
        dx=9 if best["범위"] < 60 else -9,
        dy=-10,
        fontSize=12,
        fontWeight="bold",
        color="#059669"
    ).encode(x="범위:Q", y="순이익:Q", text="label:N")

    chart = (zero_rule + zero_txt + line + now_rule + now_txt + peak_rule + peak_pt + peak_txt).properties(height=315).configure_view(strokeWidth=0)
    st.altair_chart(chart, use_container_width=True)

    # 시안 스타일 인라인 2줄 범례 (그래픽 심볼 직접 렌더링)
    st.markdown(f"""
    <div style="display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; padding-top:8px; margin-top:4px; border-top:1px solid #F1F5F9; font-size:0.82rem; color:#475569;">
      <span style="display:inline-flex; align-items:center; gap:6px;">
        <span style="display:inline-block; width:16px; height:3px; background:#0097B2; border-radius:2px;"></span>
        <b style="color:#1E293B;">실선</b> 범위별 예상 순이익
      </span>
      <span style="display:inline-flex; align-items:center; gap:6px;">
        <span style="display:inline-block; width:16px; border-top:2px dashed #64748B;"></span>
        <b style="color:#1E293B;">점선</b> 현재 설정 ({pct:.1f}%)
      </span>
      <span style="display:inline-flex; align-items:center; gap:6px;">
        <span style="display:inline-block; width:9px; height:9px; background:#10B981; border-radius:50%;"></span>
        <b style="color:#1E293B;">초록 점</b> 순이익 최대 범위 ({best['범위']:.1f}%)
      </span>
      <span style="display:inline-flex; align-items:center; gap:6px;">
        <span style="display:inline-block; width:16px; border-top:1.5px dashed #94A3B8;"></span>
        <b style="color:#1E293B;">회색선</b> 손익 0
      </span>
    </div>
    """, unsafe_allow_html=True)

# 2) 오른쪽 카드: 채널별 추천 범위 (시안 스타일 2줄 채널명 + 민트 하이라이트 행 + 하단 회색 안내 박스)
with c2, core.card("acts"):
    core.title("채널별 추천 범위", "채널 비용별 순이익 최대 범위")
    ACTS = [(ic, k, round(fee) if k == "쿠폰" else c) for k, (ic, _, c) in core.CHANNEL.items() if k != "앱 내 배너"]

    closest_idx = int(np.argmin([abs(c - cost) for _, _, c in ACTS]))

    tr_html = []
    for idx, (ic, k, c) in enumerate(ACTS):
        g = pd.DataFrame([sim(N * x / 100, c) for x in grid], columns=["n", "pr", "cv", "net"])
        i = g["net"].idxmax()
        max_net = float(g.at[i, "net"])
        rng_txt = f"상위 {grid[i]:.1f}%" if max_net > 0 else "발송 보류"
        cnt_txt = f"{int(g.at[i, 'n']):,}명" if max_net > 0 else "-"
        pr_txt = f"{g.at[i, 'pr']:.0%}" if max_net > 0 else "-"
        net_txt = money_full(max_net)

        is_sel = (idx == closest_idx)
        row_style = (
            "background:#ECFEFF; border-top:1px solid #A5F3FC; border-bottom:1px solid #A5F3FC;"
            if is_sel else "border-bottom:1px solid #F1F5F9;"
        )
        td_pad = "padding:11px 10px; vertical-align:middle;"
        net_color = "#0F172A" if max_net > 0 else "#DC2626"

        tr_html.append(
            f'<tr style="{row_style}">'
            f'<td style="{td_pad} text-align:left; line-height:1.35;">'
            f'<div style="font-weight:700; color:#0F172A; font-size:0.88rem;">{k}</div>'
            f'<div style="color:#64748B; font-size:0.78rem;">(NT${c})</div>'
            f'</td>'
            f'<td style="{td_pad} text-align:right; white-space:nowrap; color:#1E293B; font-size:0.86rem;">{rng_txt}</td>'
            f'<td style="{td_pad} text-align:right; white-space:nowrap; color:#1E293B; font-size:0.86rem;">{cnt_txt}</td>'
            f'<td style="{td_pad} text-align:right; white-space:nowrap; color:#1E293B; font-size:0.86rem;">{pr_txt}</td>'
            f'<td style="{td_pad} text-align:right; white-space:nowrap; font-weight:700; color:{net_color}; font-size:0.88rem;">{net_txt}</td>'
            f'</tr>'
        )

    th_style = "padding:8px 10px 10px 10px; border-bottom:1.5px solid #E2E8F0; color:#475569; font-weight:700; font-size:0.8rem; line-height:1.3;"
    table_html = (
        '<table style="width:100%; border-collapse:collapse; margin-top:4px;">'
        '<thead><tr>'
        f'<th style="{th_style} text-align:left;">채널<br><span style="font-weight:500; color:#64748B;">(1명 비용)</span></th>'
        f'<th style="{th_style} text-align:right;">추천 범위</th>'
        f'<th style="{th_style} text-align:right;">대상</th>'
        f'<th style="{th_style} text-align:right;">적중률</th>'
        f'<th style="{th_style} text-align:right;">순이익</th>'
        '</tr></thead>'
        f'<tbody>{"".join(tr_html)}</tbody>'
        '</table>'
    )
    st.markdown(table_html, unsafe_allow_html=True)

    # 시안 스타일 하단 회색 안내 박스
    st.markdown(f"""
    <div style="margin-top:14px; padding:11px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; font-size:0.8rem; color:#475569; line-height:1.6;">
      <div>• <b style="color:#1E293B;">추천 범위:</b> 비용이 클수록 좁아짐 (이탈 확률 높은 회원만)</div>
      <div>• <b style="color:#1E293B;">가정:</b> 회복률 {rec_pct}% · 월 요금 NT${fee:,.0f} · 유지 {months}개월</div>
    </div>
    """, unsafe_allow_html=True)