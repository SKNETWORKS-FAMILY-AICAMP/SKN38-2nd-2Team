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
y, p = D["y_te"], D["p_te"]
paid = core.col(D["X_te"], "last_paid")  # 월 요금: 마지막 결제액 또는 하루 요금 × 30
fee0 = (float(D["X_te"][paid].median()) if paid else
        float(D["X_te"]["daily_plan_price"].median() * 30) if "daily_plan_price" in D["X_te"] else 149.0)

# 위험 높은 순 누적: k명에게 보내면 그중 실제 이탈자 수 = hit[k-1]
order = np.argsort(-p.values)
hit = np.cumsum(y.values[order])
N, NY = len(p), int(y.sum())
mid_pct = float(np.clip(round((p >= D["mid"]).mean() * 100), 1, 50))

core.header("캠페인 예산", "캠페인 대상 범위 · 예산 시뮬레이션",
            "이탈 확률 상위 범위 · 1인당 비용 · 회복률(가정) 기준 대상 수 · 적중률 · 예상 순이익 산정 "
            "(대상별 대책·메시지는 리텐션 액션)", "📣 What-if")

with core.controls("camp", "🎚️ 캠페인 조건 (움직이면 바로 계산)"):
    b = st.columns([1.4, 1.1, 1.4, 1, 1.1], vertical_alignment="bottom")
    pct = b[0].slider("보낼 범위: 위험 높은 순 상위 %", 1.0, 50.0, mid_pct, 0.5, format="%.1f%%",
                      help=f"기본값 = 모델 기준선(이탈자 75%를 잡는 지점)에 해당하는 범위")
    cost = b[1].slider("1명당 비용 (NT$)", 0, 200, 30, 5, help="앱 푸시 ≈ 0 · 이메일 ≈ 5 · 할인 쿠폰 = 할인액")
    rec = b[2].slider("연락받은 이탈 예정자 중 돌아오는 비율", 0, 100, 20, 5, format="%d%%",
                      help="가정값: A/B 테스트로 실제 값을 재기 전까지 쓰는 추정치") / 100
    fee = b[3].number_input("월 요금 (NT$)", 0.0, 2000.0, fee0, 10.0, help="기본값 = 회원 월 요금 중앙값")
    months = b[4].slider("돌아온 뒤 유지 개월 (가정)", 1, 12, 6)


def sim(k, cost=cost):
    """상위 k명에게 보낼 때 → (대상, 적중률, 커버율, 순이익)"""
    k = max(int(k), 1)
    tp = int(hit[k - 1])
    return k, tp / k, tp / max(NY, 1), tp * rec * fee * months - k * cost


n, prec, cover, net = sim(N * pct / 100)
money = lambda v: (f"{'+' if v >= 0 else '−'}NT${abs(v) / 1e6:.2f}M" if abs(v) >= 1e5 else f"{'+' if v >= 0 else '−'}NT${abs(v):,.0f}")
core.gap()
k = st.columns(4)
with k[0]:
    core.kpi("보낼 회원", f"{n:,}명", f"test 회원 {N:,}명의 상위 {pct:.1f}%")
with k[1]:
    core.kpi("적중률", f"10명 중 {prec * 10:.0f}명", f"보낸 회원 중 실제 이탈 예정 {prec:.0%}", core.CYAN)
with k[2]:
    core.kpi("이탈자 커버", f"{cover:.0%}", f"전체 이탈 예정자 {NY:,}명 중 연락이 닿는 비율", core.CYAN)
with k[3]:
    core.kpi("예상 순이익", money(net), f"돌아온 회원 × NT${fee:,.0f} × {months}개월 − 비용", core.GREEN if net >= 0 else core.RED)
core.gap()

grid = np.arange(0.5, 50.5, 0.5)
G = pd.DataFrame([dict(zip(["n", "적중률", "이탈자 커버", "순이익"], sim(N * g / 100))) | {"범위": g} for g in grid])
best = G.loc[G["순이익"].idxmax()]
c1, c2 = st.columns([1.3, 1])
with c1, core.card("net"):
    core.title("범위별 예상 순이익", f"이 조건에서 최대 = 상위 {best['범위']:.1f}% ({int(best['n']):,}명) · {money(best['순이익'])}")
    base = alt.Chart(G).encode(x=alt.X("범위:Q", title="보낼 범위 (위험 높은 순 상위 %)"))
    line = base.mark_line(strokeWidth=3, color=core.CYAN).encode(y=alt.Y("순이익:Q", title="순이익 (NT$)", axis=alt.Axis(format="~s")))
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=core.GRAY).encode(y="y:Q")
    now = alt.Chart(pd.DataFrame({"x": [pct]})).mark_rule(strokeDash=[4, 3], color=core.NAVY, strokeWidth=2).encode(x="x:Q")
    top = alt.Chart(pd.DataFrame([best])).mark_point(size=120, filled=True, color=core.GREEN).encode(x="범위:Q", y="순이익:Q")
    st.altair_chart((line + zero + now + top).properties(height=280), use_container_width=True)
    st.caption("점선 = 지금 고른 범위 · 초록 점 = 순이익 최대 · 범위를 넓힐수록 확실하지 않은 회원까지 포함돼 비용이 더 빨리 늘어남")

with c2, core.card("acts"):
    core.title("대응 수단별 추천 범위", "비용별로 순이익이 가장 큰 범위")
    ACTS = [("앱 푸시", 1), ("이메일 + 설문", 5), ("갱신 안내 + 혜택", 30), (f"할인 쿠폰 1개월", round(fee))]
    rows = []
    for a, c in ACTS:
        g = pd.DataFrame([sim(N * x / 100, c) for x in grid], columns=["n", "pr", "cv", "net"])
        i = g["net"].idxmax()
        rows.append({"대응 (1명 비용)": f"{a} (NT${c})", "추천 범위": f"상위 {grid[i]:.1f}%" if g.at[i, "net"] > 0 else "보내지 않음",
                     "대상": f"{int(g.at[i, 'n']):,}명", "적중률": f"{g.at[i, 'pr']:.0%}", "순이익": f"{g.at[i, 'net'] / 1e4:+,.1f}만"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown('<div class="note">비싼 대응일수록 범위를 좁혀 확실한 회원에게만 · 값은 위 "돌아오는 비율·월 요금·유지 개월" 가정을 그대로 씀</div>',
                unsafe_allow_html=True)
core.gap()

with core.card("ab"):
    core.title("가정값 검증 방법", "A/B 테스트")
    st.markdown(f"1. 고른 범위의 {n:,}명을 무작위로 반반 → 한쪽만 연락, 다른 쪽은 연락 안 함\n"
                "2. 30일 뒤 두 그룹 재구독률 차이 = 실제 '돌아오는 비율'\n"
                "3. 위 슬라이더의 가정값을 그 실측값으로 바꾸면 순이익도 실제에 가까워짐")
