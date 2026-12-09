"""이탈 현황 대시보드 (첫 화면): 전체 이탈률 · 위험 등급 분포 · 등급별 실제 이탈률 · 주요 원인 · 영향 변수 · 리텐션 발송 현황
위험 등급 = test 회원의 모델 이탈 확률 기준 / 실제 이탈률 = 정답 실측 / 발송 현황 = 리텐션 액션의 발송 기록
"""
import pandas as pd
import streamlit as st
from app import ai_message as AI
from app import core

D = core.get()
PAGES = st.session_state["pages"]
if st.query_params.get("msno"):  # 예전 진단 링크 (/?msno=…) → 상세 진단
    st.switch_page(PAGES["회원 상세 진단"])

p, y = D["p_te"], D["y_te"]
yA = pd.concat([D["y_tr"], y])
T = pd.Series(core.tier(D, p.values), index=p.index)
n, nh, nm = len(p), int((T == "고위험").sum()), int((T == "중위험").sum())
r = D["report"]["test"]

core.header("이탈 현황", "이탈 현황 요약",
            f"전체 회원 {len(yA):,}명의 실제 이탈률 · test 회원 {n:,}명의 위험 등급 분포 · 주요 이탈 원인 · 리텐션 발송 현황",
            "📊 첫 화면", nxt="이탈 위험 회원 관리")

k = st.columns(4)
with k[0]:
    core.kpi("전체 이탈률 (실측)", f"{yA.mean():.1%}", f"회원 {len(yA):,}명 중 {int(yA.sum()):,}명 이탈")
with k[1]:
    core.kpi("고위험 회원", f"{nh:,}명", f"test {n:,}명의 {nh / n:.1%} · 확률 {D['high']:.2f} 이상", core.RED)
with k[2]:
    core.kpi("중위험 회원", f"{nm:,}명", f"test의 {nm / n:.1%} · 확률 {D['mid']:.2f}~{D['high']:.2f}", core.AMBER)
with k[3]:
    core.kpi("예측 모델 성능 (test)", f"PR-AUC {r['pr_auc']:.3f}", f"Recall {r['recall']:.0%} · Precision {r['precision']:.0%} · {D['name']}", core.CYAN)

hit = y[T == "고위험"].mean()
st.markdown(core.alert("danger", f"고위험 회원 {nh:,}명 · 우선 대응 대상",
                       f"test 회원의 {nh / n:.1%} · 이 중 실제 이탈 비율 <b>{hit:.0%}</b> (실측) · "
                       "위험 회원 목록에서 대상과 원인 확인 → 리텐션 액션에서 메시지 발송"), unsafe_allow_html=True)
b = st.columns([1, 1, 3])
if b[0].button("위험 회원 목록", icon=":material/group:", type="primary", width="stretch"):
    st.switch_page(PAGES["위험 회원 목록"])
if b[1].button("리텐션 액션", icon=":material/lightbulb:", width="stretch"):
    st.switch_page(PAGES["리텐션 액션"])
core.gap()

TIERS = ["고위험", "중위험", "저위험"]
c1, c2 = st.columns(2)
with c1, core.card("tier"):
    core.title("위험 등급별 회원 분포", f"test 회원 {n:,}명 · 모델 이탈 확률 기준")
    cnt = T.value_counts()
    st.markdown("".join(core.bar(f"<b>{t}</b>", f"{cnt.get(t, 0):,}명 ({cnt.get(t, 0) / n:.1%})", cnt.get(t, 0) / n,
                                 core.tier_color(t)) for t in TIERS), unsafe_allow_html=True)
with c2, core.card("rate"):
    core.title("위험 등급별 실제 이탈률", f"test 정답 실측 · 세로선 = 전체 평균 {y.mean():.1%}")
    rate = y.groupby(T).mean()
    st.markdown("".join(core.bar(f"<b>{t}</b>", f"{rate.get(t, 0):.1%}", rate.get(t, 0), core.tier_color(t), y.mean())
                        for t in TIERS), unsafe_allow_html=True)
core.gap()

c3, c4 = st.columns(2)
R = core.reasons(D["data"], D["name"])
with c3, core.card("cause"):
    cc = R["cause"].value_counts()
    core.title("주요 이탈 원인별 위험 회원", f"중위험 이상 {len(R):,}명 · 회원별 SHAP 1순위 요인 묶음")
    st.markdown("".join(core.bar(core.ACTION[c][0], f"{v:,}명 ({v / len(R):.1%})", v / cc.max(), core.CYAN)
                        for c, v in cc.items()), unsafe_allow_html=True)
    st.caption("원인 = 모델이 이탈 확률을 가장 크게 올린 요인 (실제 이탈 사유 조사 결과 아님)")
with c4, core.card("imp"):
    top = core.global_importance(D["data"], D["name"]).head(8)
    core.title("주요 영향 변수 TOP 8", "평균 |SHAP| · 이탈 확률 변화량 %p")
    st.markdown("".join(core.bar(core.label(c), f"{v * 100:.1f}%p", v / top.iloc[0], core.CYAN if i == 0 else core.CYAN_L)
                        for i, (c, v) in enumerate(top.items())), unsafe_allow_html=True)
core.gap()

with core.card("activity"):
    log = AI.load()
    core.title("리텐션 활동 현황", f"발송 기록 {len(log)}건")
    if log:
        L = pd.DataFrame(log)
        k2 = st.columns(3)
        k2[0].metric("발송 요청 회원 (실험군)", f"{int(L['실험군 발송'].sum()):,}명")
        k2[1].metric("대조군 (미발송)", f"{int(L['대조군'].sum()):,}명")
        k2[2].metric("최근 발송", L["발송 시각"].iloc[-1])
        st.dataframe(L[["발송 시각", "원인 묶음", "대상", "실험군 발송", "채널", "상태"]].iloc[::-1].head(5),
                     hide_index=True, width="stretch")
    else:
        st.markdown(core.alert("info", "발송 기록 없음", "리텐션 액션에서 메시지 생성 → 점검 → 발송하면 여기에 집계"),
                    unsafe_allow_html=True)
    st.caption("재구독 효과는 발송 30일 뒤 실험군·대조군 재구독률 비교로 확인 (현재 데이터에는 발송 후 결과 없음)")
