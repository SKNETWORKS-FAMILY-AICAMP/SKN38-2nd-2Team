"""이탈 현황 대시보드 (첫 화면): 전체 이탈률 · 위험 등급 분포 · 등급별 실제 이탈률 · 주요 원인 · 영향 변수 · 리텐션 발송 현황
상단 위험 등급 = test 예측 기준 / 하단 예측 신호 = 전체 회원 기준 / 실제 이탈률 = 정답 실측
"""
from html import escape

import pandas as pd
import streamlit as st
from app import ai_message as AI
from app import core

SIGNAL_GROUPS = {
    "auto": "자동갱신 꺼짐·해지",
    "gap": "청취 공백",
    "drop": "청취량·청취 패턴",
    "tenure": "거래 횟수·가입 기간",
    "cancel": "해지 이력",
    "price": "결제 금액·할인",
    "etc": "기타·요금제 기간",
}
SIGNAL_LABELS = {
    "last_ok_renew": SIGNAL_GROUPS["auto"],
    "days_since_last_log": "마지막 청취 후 경과일",
    "last_listen_gap": "마지막 청취 후 경과일",
    "cancel_ratio": "해지 거래 비율",
    "secs_7d_sum": "최근 7일 청취 시간",
    "secs_14d_sum": "최근 14일 청취 시간",
    "tx_cnt": "거래 횟수",
}
SIGNAL_CSS = f"""
<style>
.signals {{
    --signal-text:{core.NAVY}; --signal-muted:{core.GRAY};
    --signal-cyan:{core.CYAN}; --signal-blue:{core.INK};
    --signal-emphasis:{core.INK};
}}
""" """
.signals {color:var(--signal-text); font-size:.95rem; font-variant-numeric:tabular-nums}
.signals h2 {color:inherit; margin:0 0 .35rem; padding:0; font-size:1.45rem; line-height:1.3}
.signals p, .signals small {color:var(--signal-muted)}
.signals p {margin:0; font-size:.85rem}
.signals .signal-subtitle {margin-bottom:1.15rem}
.signals .signal-note {margin-top:.9rem}
.signals table {width:100%; border-collapse:collapse; table-layout:fixed; line-height:1.35}
.signals th, .signals td {padding:.65rem .15rem; border-bottom:1px solid #DCEAF2}
.signals th[scope=row] {text-align:left; width:38%}
.signals tbody th {font-weight:500}
.signals .rank {text-align:right; vertical-align:middle}
.signals .rank:nth-child(2) {--signal-fill:var(--signal-cyan)}
.signals .rank:nth-child(3) {--signal-fill:var(--signal-blue)}
.signals thead .rank, .signals .rank-best {color:var(--signal-emphasis)}
.signals .scale {display:flex; justify-content:space-between; gap:.1rem; margin-top:.25rem; font-weight:400}
.signals .signal-track {height:6px; background:#E6EEF3; border-radius:8px; margin-top:.3rem}
.signals .signal-fill {display:block; height:100%; background:var(--signal-fill,var(--signal-cyan)); border-radius:inherit}
.signals .signal-list {margin:0; padding:0; list-style:none}
.signals .signal-list li {display:grid; grid-template-columns:1.25rem minmax(0,1fr); gap:.45rem; margin:0 0 .75rem}
.signals .signal-line {display:flex; justify-content:space-between; align-items:baseline; gap:.4rem}
.signals .signal-line small {white-space:nowrap; font-size:.88rem}
</style>
"""


@st.cache_data(show_spinner="예측 신호 집계 중…")
def signal_summary(data_name, model):
    data = core._load(data_name)
    features = pd.concat([data["X_tr"], data["X_te"]])
    observed = pd.concat([data["y_tr"], data["y_te"]])
    # 전체 회원을 동일한 최종 모델과 중위험 임계값으로 분류한다.
    risk = features.loc[core.predict_rows(data, features) >= data["mid"]]
    counts = pd.DataFrame(0, index=list(SIGNAL_GROUPS), columns=[1, 2])
    if not risk.empty:
        signals = core.contrib(data, risk)
        ranked = (-signals.to_numpy()).argsort(axis=1)[:, :2]
        for rank, indices in enumerate(ranked.T, 1):
            groups = pd.Series(signals.columns.to_numpy()[indices]).map(core.CAUSE)
            groups = groups.replace({"pay": "price", "plan": "etc"}).fillna("etc")
            counts[rank] = groups.value_counts().reindex(counts.index, fill_value=0)

    churned = features.loc[observed.eq(1)]
    top = pd.Series(dtype=float)
    if not churned.empty:
        top = core.contrib(data, churned).clip(lower=0).mean().loc[lambda s: s.gt(0)].nlargest(8)
    return len(risk), counts, len(churned), top


def signal_bar(fraction):
    return (f'<div class="signal-track" aria-hidden="true">'
            f'<span class="signal-fill" style="width:{fraction:.2%}"></span></div>')


def risk_signal_table(counts):
    totals = counts.sum()
    peaks = counts.max()
    scale = '<small class="scale" aria-hidden="true"><span>0%</span><span>50%</span><span>100%</span></small>'
    rows = []
    for group, row in counts.iterrows():
        cells = []
        for rank, count in row.items():
            share = count / totals[rank] if totals[rank] else 0
            value = f'{share:.2%}'
            if count and count == peaks[rank]:
                value = f'<strong class="rank-best">{value}</strong>'
            cells.append(f'<td class="rank">{value} <small>({count:,}명)</small>{signal_bar(share)}</td>')
        rows.append(f'<tr><th scope="row">{SIGNAL_GROUPS[group]}</th>{"".join(cells)}</tr>')
    return (f'<table aria-label="위험 신호 순위별 비중과 인원"><colgroup><col style="width:38%"><col><col></colgroup>'
            f'<thead><tr><th scope="col" style="text-align:left">위험 신호</th>'
            f'<th scope="col" class="rank">1순위{scale}</th><th scope="col" class="rank">2순위{scale}</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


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

risk_count, counts, churn_count, top = signal_summary(D["data"], D["name"])
st.html(SIGNAL_CSS)
c3, c4 = st.columns(2)
with c3, core.card("cause"):
    table = risk_signal_table(counts) if risk_count else '<p>고·중위험으로 분류된 회원이 없습니다.</p>'
    note = ('<p class="signal-note">회원별 SHAP 상위 2개 변수 집계 · 각 순위 인원 대비 비중을 소수점 둘째 자리까지 표시</p>'
            if risk_count else "")
    st.html(f'<section class="signals" aria-labelledby="risk-signals"><h2 id="risk-signals">위험 회원에게 자주 나타난 신호</h2>'
            f'<p class="signal-subtitle">전체 회원 {len(yA):,}명 분류 결과 · 고·중위험 {risk_count:,}명</p>'
            f'{table}{note}</section>')
with c4, core.card("imp"):
    rows = []
    for rank, (feature, value) in enumerate(top.items(), 1):
        label = escape(SIGNAL_LABELS.get(feature, core.label(feature)))
        rows.append(f'<li><span aria-hidden="true">{rank}</span><div><div class="signal-line">'
                    f'<strong>{label}</strong><small>{value * 100:.2f}%p</small></div>'
                    f'{signal_bar(value / top.iloc[0])}</div></li>')
    chart = (f'<ol class="signal-list" role="list">{"".join(rows)}</ol>' if rows
             else '<p>표시할 양의 예측 기여도가 없습니다.</p>')
    st.html(f'<section class="signals" aria-labelledby="churn-signals"><h2 id="churn-signals">실제 이탈자의 주요 예측 신호</h2>'
            f'<p class="signal-subtitle">실제 이탈자 {churn_count:,}명 · 모델 예측을 높인 평균 기여 순위</p>'
            f'{chart}<p class="signal-note">%p는 이탈 예측 확률을 높인 평균 기여도 · 가장 큰 기여도를 기준으로 막대 표시</p></section>')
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
