"""선택한 회원 범위의 이탈 확률과 캠페인 비용 가정으로 순이익을 추정한다."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from app import core

D = core.get()
X, probabilities, tiers = core.prediction_population(D["data"], D["name"])
core.header("캠페인 예산", "캠페인 대상 범위 · 예산 시뮬레이션",
            "이탈 확률 상위 범위 · 1인당 비용 · 회복률(가정) 기준 대상 수 · 예상 이탈 비중 · 예상 순이익 산정 "
            "(대상별 대책·메시지는 리텐션 액션)", "📣 What-if")
scope = st.radio("대상 위험도", ["고·중위험", "고위험", "중위험", "전체"], horizontal=True,
                 help="전체는 저위험 회원도 포함합니다. 이 설정은 예산 시뮬레이션에만 적용됩니다.")
if scope == "전체":
    selected = probabilities
elif scope == "고·중위험":
    selected = probabilities.loc[tiers.isin(["고위험", "중위험"])]
else:
    selected = probabilities.loc[tiers.eq(scope)]
p = selected.sort_values(ascending=False)
if p.empty:
    st.info(f"{scope} 범위에 해당하는 회원이 없습니다.")
    st.stop()

target = X.loc[p.index]
paid = core.col(target, "last_paid")
fee0 = (float(target[paid].median()) if paid else
        float(target["daily_plan_price"].median() * 30) if "daily_plan_price" in target else 149.0)

expected = p.cumsum().to_numpy()
N, total_expected = len(p), float(expected[-1])

with core.controls("camp", "🎚️ 캠페인 조건 (움직이면 바로 계산)"):
    b = st.columns([1.4, 1.1, 1.4, 1, 1.1], vertical_alignment="bottom")
    pct = b[0].slider("보낼 범위: 이탈 확률 상위 %", 1.0, 100.0, 100.0, 0.5, format="%.1f%%",
                      help="선택한 위험도 범위 안에서 이탈 확률이 높은 순으로 선택합니다.")
    cost = b[1].slider("1명당 비용 (NT$)", 0, 200, 30, 5, help="앱 푸시 ≈ 0 · 이메일 ≈ 5 · 할인 쿠폰 = 할인액")
    rec = b[2].slider("연락 대상 중 이탈 예상 회원의 회복률", 0, 100, 20, 5, format="%d%%",
                      help="가정값: A/B 테스트로 실제 값을 재기 전까지 쓰는 추정치") / 100
    fee = b[3].number_input("월 요금 (NT$)", 0.0, 2000.0, fee0, 10.0, help="기본값 = 회원 월 요금 중앙값")
    months = b[4].slider("돌아온 뒤 유지 개월 (가정)", 1, 12, 6)


def sim(k, cost=cost):
    """상위 k명에게 보낼 때 → (대상, 적중률, 커버율, 순이익)"""
    k = min(max(round(k), 1), N)
    estimate = float(expected[k - 1])
    return k, estimate / k, estimate / total_expected if total_expected else 0, estimate * rec * fee * months - k * cost


n, prec, cover, net = sim(N * pct / 100)
money = lambda v: (f"{'+' if v >= 0 else '−'}NT${abs(v) / 1e6:.2f}M" if abs(v) >= 1e5 else f"{'+' if v >= 0 else '−'}NT${abs(v):,.0f}")
core.gap()
k = st.columns(4)
with k[0]:
    core.kpi("보낼 회원", f"{n:,}명", f"{scope} {N:,}명의 상위 {pct:.1f}%")
with k[1]:
    core.kpi("평균 이탈 예측 확률", f"{prec:.1%}", f"예상 이탈 인원 약 {prec * n:,.0f}명", core.CYAN)
with k[2]:
    core.kpi("예상 이탈 비중", f"{cover:.1%}", f"{scope} 회원의 예상 이탈 대비", core.CYAN)
with k[3]:
    core.kpi("예상 순이익", money(net), f"예상 회복 회원 × NT${fee:,.0f} × {months}개월 − 비용", core.GREEN if net >= 0 else core.RED)
core.gap()

grid = np.arange(1.0, 100.5, 0.5)
G = pd.DataFrame([dict(zip(["n", "평균 예측 확률", "예상 이탈 비중", "순이익"], sim(N * g / 100))) | {"범위": g} for g in grid])
best = G.loc[G["순이익"].idxmax()]
c1, c2 = st.columns([1.3, 1])
with c1, core.card("net"):
    core.title("범위별 예상 순이익", f"이 조건에서 최대 = 상위 {best['범위']:.1f}% ({int(best['n']):,}명) · {money(best['순이익'])}")
    base = alt.Chart(G).encode(x=alt.X("범위:Q", title="보낼 범위 (위험 높은 순 상위 %)"))
    line = base.mark_line(strokeWidth=3, color=core.CYAN).encode(y=alt.Y("순이익:Q", title="순이익 (NT$)", axis=alt.Axis(format="~s")))
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=core.GRAY).encode(y="y:Q")
    now = alt.Chart(pd.DataFrame({"x": [pct]})).mark_rule(strokeDash=[4, 3], color=core.NAVY, strokeWidth=2).encode(x="x:Q")
    top = alt.Chart(pd.DataFrame([best])).mark_point(size=120, filled=True, color=core.GREEN).encode(x="범위:Q", y="순이익:Q")
    st.altair_chart((line + zero + now + top).properties(height=280), width="stretch", alt=f"{scope} 회원 중 대상 비율에 따른 예상 순이익")
    st.caption("점선 = 지금 고른 범위 · 초록 점 = 순이익 최대 · 예상 이탈은 회원별 예측 확률을 합산해 추정")

with c2, core.card("acts"):
    core.title("대응 수단별 추천 범위", "비용별로 순이익이 가장 큰 범위")
    ACTS = [("앱 푸시", 1), ("이메일 + 설문", 5), ("갱신 안내 + 혜택", 30), (f"할인 쿠폰 1개월", round(fee))]
    rows = []
    for a, c in ACTS:
        g = pd.DataFrame([sim(N * x / 100, c) for x in grid], columns=["n", "pr", "cv", "net"])
        i = g["net"].idxmax()
        rows.append({"대응 (1명 비용)": f"{a} (NT${c})", "추천 범위": f"상위 {grid[i]:.1f}%" if g.at[i, "net"] > 0 else "보내지 않음",
                     "대상": f"{int(g.at[i, 'n']):,}명", "평균 예측 확률": f"{g.at[i, 'pr']:.0%}", "순이익": f"{g.at[i, 'net'] / 1e4:+,.1f}만"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown('<div class="note">비싼 대응일수록 범위를 좁혀 확실한 회원에게만 · 값은 위 "돌아오는 비율·월 요금·유지 개월" 가정을 그대로 씀</div>',
                unsafe_allow_html=True)
core.gap()

with core.card("ab"):
    core.title("가정값 검증 방법", "A/B 테스트")
    st.markdown(f"1. 고른 범위의 {n:,}명을 무작위로 반반 → 한쪽만 연락, 다른 쪽은 연락 안 함\n"
                "2. 30일 뒤 두 그룹 재구독률 차이 = 실제 '돌아오는 비율'\n"
                "3. 위 슬라이더의 가정값을 그 실측값으로 바꾸면 순이익도 실제에 가까워짐")
