"""위험 회원 목록: test 회원을 이탈 확률 순으로 · 위험도 KPI · 원인·대책 표 · CSV
체크 = 선택 (1명 → 요약 + [진단 보기] / 여러 명 → 묶음 분석: 공통 요인 SHAP · 유지 회원 대비 값 · 공통 대책 → 리텐션 액션으로 넘기기)
위험도: 고위험 ≥ OOF Recall 0.5 임계값 / 중위험 ≥ 최종 임계값(Recall 0.75) / 저위험
"""
import pandas as pd
import streamlit as st
from app import core

D = core.get()
X, p = D["X_te"], D["p_te"]
R = core.reasons(D["data"], D["name"])
PAGES = st.session_state["pages"]

# ── 목록 표 ──
auto, gap, cancel = (core.col(X, *core.ROLE[k]) for k in ("auto", "gap", "cancel"))
df = pd.DataFrame({"이탈 확률": p, "위험도": core.tier(D, p.values)}, index=X.index)
if auto:
    df["자동갱신"] = X[auto].map(lambda v: core.fmt(auto, v))
if gap:
    df["청취 공백"] = X[gap].map(lambda v: core.fmt(gap, v))
if cancel:
    df["해지"] = X[cancel].map(lambda v: core.fmt(cancel, v) if core.LABEL[cancel][1] == "p" else f"{v:.0f}회")
df["가장 큰 원인"] = R["cause"].map(lambda k: core.ACTION[k][0]).reindex(df.index)
df["추천 대책"] = R["cause"].map(lambda k: core.ACTION[k][1]).reindex(df.index)
df["채널·비용"] = R["cause"].map(lambda k: f"{core.ACTION[k][3]} · {core.ACTION[k][4]}").reindex(df.index)
df = df.sort_values("이탈 확률", ascending=False)

n_high, n_mid = (df["위험도"] == "고위험").sum(), (df["위험도"] == "중위험").sum()
core.header("위험 회원 목록", "이탈 위험 회원 목록",
            f"test 회원 {len(df):,}명 · 고위험 {n_high:,}명 · 중위험 {n_mid:,}명 · 이탈 확률 순 정렬 · 회원별 주요 원인 · 추천 대책 · 채널·비용",
            nxt="1명 선택 → 회원 상세 진단 / 여러 명 선택 → 리텐션 액션")

# ── 상단 바: 필터 ──
with core.controls("risk", "🔎 필터"):
    f = st.columns([2, 1.6, 1, 1.3], vertical_alignment="bottom")
    tiers = f[0].segmented_control("위험도", ["고위험", "중위험", "저위험", "전체"], default="고위험") or "전체"
    causes = f[1].multiselect("가장 큰 원인", sorted(df["가장 큰 원인"].dropna().unique()), placeholder="전체")
    a = f[2].selectbox("자동갱신", ["전체", "켬", "끔"]) if auto else "전체"
    find = f[3].text_input("회원 ID 검색", placeholder="앞 몇 글자")
view = df if tiers == "전체" else df[df["위험도"] == tiers]
if causes:
    view = view[view["가장 큰 원인"].isin(causes)]
if a != "전체":
    view = view[view["자동갱신"] == a]
if find:
    view = view[view.index.str.startswith(find)]
core.gap()

# ── KPI ──
k = st.columns(4)
with k[0]:
    core.kpi(f"고위험 ({D['high']:.2f} 이상)", f"{n_high:,}명", f"전체의 {n_high / len(df):.1%}", core.RED)
with k[1]:
    core.kpi(f"중위험 ({D['mid']:.2f}~{D['high']:.2f})", f"{n_mid:,}명", f"전체의 {n_mid / len(df):.1%}", core.AMBER)
with k[2]:
    hit = df[df["위험도"] != "저위험"]
    core.kpi("중위험 이상 실제 이탈 비율", f"{D['y_te'].loc[hit.index].mean():.0%}", "test 정답 기준 (정밀도)")
with k[3]:
    if auto:
        core.kpi("자동갱신 꺼진 고위험", f"{((df['위험도'] == '고위험') & (df['자동갱신'] == '끔')).sum():,}명", "전환 혜택 대상", core.INK)
    else:
        core.kpi("현재 목록", f"{len(view):,}명", "필터 적용")
core.gap()

# ── 목록 ──
with core.card("list"):
    h1, h2 = st.columns([3, 1], vertical_alignment="center")
    with h1:
        core.title(f"{tiers} 회원 목록", f"{len(view):,}명 · 체크 시 하단에 분석 (1명 = 상세 진단 연결, 여러 명 = 묶음 분석)")
    h2.download_button("⬇ CSV 다운로드", view.to_csv(index_label="msno").encode("utf-8-sig"), "risk_members.csv",
                       type="primary", width="stretch")
    show = view.head(1000).reset_index(names="회원(msno)")
    show["회원(msno)"] = show["회원(msno)"].map(core.short)
    show["이탈 확률"] = show["이탈 확률"] * 100
    ev = st.dataframe(show, hide_index=True, on_select="rerun", selection_mode="multi-row", height=420, key="risk_tbl",
                      column_config={"이탈 확률": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})
    if len(view) > 1000:
        st.caption("화면에는 상위 1,000명만 표시 · 전체는 CSV")

picked = list(view.index[ev.selection.rows])
st.session_state["picked"] = picked
core.gap()

# ── 선택 1명: 요약 + 진단 연결 ──
if len(picked) == 1:
    m = picked[0]
    S = core.contrib(D, X.loc[[m]]).iloc[0].sort_values(ascending=False)
    with core.card("one"):
        a1, a2 = st.columns([3, 1], vertical_alignment="center")
        a1.markdown(f'<div class="ttl">{core.short(m)} · 이탈 확률 {p[m]:.0%} {core.badge(df.at[m, "위험도"], core.tier_color(df.at[m, "위험도"]))}'
                    f'</div>위험을 올린 요인: ' + " · ".join(f"<b>{core.label(c)}</b> +{v * 100:.1f}%p" for c, v in S.head(3).items() if v > 0),
                    unsafe_allow_html=True)
        if a2.button("🎯 회원 상세 진단 보기 →", type="primary", width="stretch"):
            st.session_state["msno"] = m
            st.switch_page(PAGES["회원 상세 진단"])

# ── 선택 여러 명: 묶음 분석 ──
elif len(picked) > 1:
    G = X.loc[picked]
    S = core.contrib(D, G)
    mean_s = S.mean().sort_values(key=abs, ascending=False)
    cause = R["cause"].reindex(picked).dropna()
    top_cause = cause.value_counts()
    st.markdown(f'<div class="ttl" style="font-size:1.25rem">☑ 선택한 {len(picked)}명 묶음 분석</div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns([1, 1.3, 1.3])
    with b1, core.card("g_sum"):
        core.title("묶음 요약")
        tier_cnt = df.loc[picked, "위험도"].value_counts()
        st.markdown(f'<div class="kpi" style="box-shadow:none;padding:0;min-height:0"><div class="l">평균 이탈 확률</div>'
                    f'<div class="v">{p[picked].mean():.0%}</div></div>' +
                    " ".join(core.badge(f"{t} {n}명", core.tier_color(t)) for t, n in tier_cnt.items()), unsafe_allow_html=True)
        if len(top_cause):
            k0 = top_cause.index[0]
            st.markdown(f'<div class="note">공통 1순위 원인: <b>{core.ACTION[k0][0]}</b> ({top_cause.iloc[0] / len(cause):.0%})<br>'
                        f'→ 묶음 대책: <b>{core.ACTION[k0][1]}</b><br><small>{core.ACTION[k0][2]} · {core.ACTION[k0][3]} · 비용 '
                        f'{core.ACTION[k0][4]}</small></div>', unsafe_allow_html=True)
    with b2, core.card("g_shap"):
        core.title("이 묶음을 위험하게 만드는 공통 요인", "평균 SHAP, 확률 %p")
        st.markdown(core.shap_bars(mean_s, n=7), unsafe_allow_html=True)
    with b3, core.card("g_cmp"):
        core.title("유지 회원 대비 값", "공통 요인 상위 5개")
        keep = D["X_tr"][D["y_tr"] == 0]
        rows = [{"변수": core.label(c), "선택 평균": core.fmt(c, G[c].mean()), "유지 평균": core.fmt(c, keep[c].mean()),
                 "방향": "위험↑" if mean_s[c] > 0 else "위험↓"} for c in mean_s.index[:5]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("💡 선택 회원 리텐션 액션 →", type="primary", width="stretch"):
        st.switch_page(PAGES["리텐션 액션"])
    if c2.button("🎯 첫 번째 회원 상세 진단 →", width="stretch"):
        st.session_state["msno"] = picked[0]
        st.switch_page(PAGES["회원 상세 진단"])
