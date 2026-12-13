"""위험 회원 목록: 이탈 확률 순 · 필터(위험도 · 조치 상태 · 자동갱신 · 원인 · ID) · KPI 요약 · CSV · 상세 진단 / 리텐션 캠페인."""
import pandas as pd
import streamlit as st
from app import ai_message as AI
from app import core

D = core.get()
X, p = D["X_te"], D["p_te"]
R = core.reasons(D["data"], D["name"])
PAGES = st.session_state["pages"]

STATE = {
    "미조치": ("#FDEDF1", "#C8294D"),
    "발송 완료": ("#E7F6EF", "#0F7A4C"),
}
TIER = {"고위험": core.RED, "중위험": core.AMBER, "저위험": core.GRAY}
COLS = [
    c for c in (
        core.col(X, *core.ROLE["auto"]),
        core.col(X, "secs_30d_sum", "secs_all"),
        core.col(X, *core.ROLE["gap"]),
        core.col(X, *core.ROLE["tx"]),
    )
    if c
]


def state(index):
    s = pd.Series("미조치", index=index)
    for r in AI.load():
        s[s.index.isin(r.get("회원", []))] = "발송 완료"
    return s


df = pd.DataFrame({"이탈 확률": p * 100, "위험도": core.tier(D, p.values)}, index=X.index)
for c in COLS:
    df[core.label(c)] = X[c].map(lambda v, c=c: core.fmt(c, v))
cause = R["cause"].reindex(df.index)
df["이탈 원인"] = cause.map(lambda k: core.ACTION[k][0] if pd.notna(k) else "")
df["조치 상태"] = state(df.index)
df = df.sort_values("이탈 확률", ascending=False)

n = df["위험도"].value_counts()
core.header(
    "위험 회원 목록",
    "이탈 위험 회원 목록",
    f"예측 대상 {len(df):,}명 · 위험 등급·조치 상태별 필터링 및 캠페인 타깃 선별",
)

# ── 1단: 필터 및 액션 바 ──
with core.controls("rsk", "타깃 회원 필터링"):
    f = st.columns([1.85, 1.0, 0.95, 1.45, 1.15], vertical_alignment="bottom")
    tiers = f[0].segmented_control("위험 등급", ["고위험", "중위험", "저위험", "전체"], default="고위험", width="stretch") or "전체"
    status_sel = f[1].selectbox("조치 상태", ["전체", "미조치", "발송 완료"])
    auto = COLS[0] if COLS and core.LABEL.get(COLS[0], ("", ""))[1] == "b" else None
    a = f[2].selectbox("자동갱신", ["전체", "켬", "끔"]) if auto else "전체"
    causes = f[3].multiselect("이탈 원인", [v[0] for k, v in core.ACTION.items() if (cause == k).any()], placeholder="전체")
    find = f[4].text_input("회원 ID 검색", placeholder="앞 6자리 입력")
    row2 = st.columns([3.3, 0.8, 1.35, 1.85], vertical_alignment="center")

view = df if tiers == "전체" else df[df["위험도"] == tiers]
if status_sel != "전체":
    view = view[view["조치 상태"] == status_sel]
if a != "전체":
    view = view[X.loc[view.index, auto].ge(0.5) == (a == "켬")]
if causes:
    view = view[view["이탈 원인"].isin(causes)]
if find:
    view = view[view.index.str.startswith(find)]

# ── 2단: 현재 필터 기준 핵심 요약 KPI 4열 ──
total_view = len(view)
unacted_cnt = int((view["조치 상태"] == "미조치").sum())
done_cnt = int((view["조치 상태"] == "발송 완료").sum())
done_rate = done_cnt / total_view if total_view else 0.0
avg_prob = float(view["이탈 확률"].mean()) if total_view else 0.0
coupon_cnt = int(((view["위험도"] == "고위험") & (view["조치 상태"] == "미조치")).sum())
tier_kpi_color = core.NAVY if tiers == "전체" else TIER[tiers]

k = st.columns(4)
with k[0]:
    core.kpi("필터 조회 회원", f"{total_view:,}명", f"전체 대비 {total_view / max(len(df), 1):.1%}", tier_kpi_color)
with k[1]:
    core.kpi("미조치 잔여 인원", f"{unacted_cnt:,}명", f"발송 완료 {done_cnt:,}명 · 조치율 {done_rate:.1%}", core.RED if unacted_cnt else core.GREEN)
with k[2]:
    core.kpi("평균 이탈 확률", f"{avg_prob:.1f}%", f"최고 {view['이탈 확률'].max():.0f}% · 최저 {view['이탈 확률'].min():.0f}%" if total_view else "조회 결과 없음", core.NAVY)
with k[3]:
    core.kpi("할인 쿠폰 대상", f"{coupon_cnt:,}명", "고위험 미조치 대상 (1개월 할인)", core.AMBER if coupon_cnt else core.GRAY)

# ── 3단: 위험 회원 목록 테이블 ──
with core.card("list"):
    core.head("위험 회원 명단", "좌측 체크박스로 개별 회원을 선택해 상세 진단하거나 캠페인으로 전달할 수 있습니다.")
    stat_cols = [core.label(c) for c in COLS]
    ordered_cols = ["회원 ID", "위험도", "이탈 확률", "조치 상태", "이탈 원인", *stat_cols]
    show = view.head(1000).reset_index(names="회원 ID")[ordered_cols]
    show["회원 ID"] = show["회원 ID"].map(core.short)

    sty = (
        show.style
        .map(lambda v: f"background-color:{TIER[v]};color:#fff;font-weight:700", subset=["위험도"])
        .map(lambda v: f"background-color:{STATE[v][0]};color:{STATE[v][1]};font-weight:600", subset=["조치 상태"])
    )
    ev = st.dataframe(
        sty,
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        height=540,
        key="risk_tbl",
        width="stretch",
        column_config={
            "회원 ID": st.column_config.TextColumn(width="small"),
            "위험도": st.column_config.TextColumn(width="small"),
            "이탈 확률": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100, width="small"),
            "조치 상태": st.column_config.TextColumn(width="small"),
            "이탈 원인": st.column_config.TextColumn(width="medium"),
        },
    )
    st.caption(
        f"현재 조건 {total_view:,}명 중 상위 {min(total_view, 1000):,}명 표시"
        + (" · 전체 명단은 상단 CSV로 다운로드" if total_view > 1000 else " · 좌측 체크박스로 개별 선택 가능")
    )

picked = list(view.index[ev.selection.rows])
target = picked or list(view.index)
st.session_state["picked"] = picked

# ── 필터 바 2줄: 적용 조건 요약 · CSV · 상세 진단 · 리텐션 캠페인 실행 ──
cond = (
    [f"등급: {tiers}"]
    + ([f"조치: {status_sel}"] if status_sel != "전체" else [])
    + ([f"자동갱신: {a}"] if a != "전체" else [])
    + ([f"원인 {len(causes)}건"] if causes else [])
    + ([f"ID: {find}…"] if find else [])
    + ([f"체크 {len(picked):,}명"] if picked else [f"조회 {total_view:,}명"])
)
row2[0].markdown(
    '<div class="chips"><span style="font-weight:600;color:#475569">적용 조건:</span>'
    + "".join(f'<span class="chip">{c}</span>' for c in cond)
    + "</div>",
    unsafe_allow_html=True,
)
row2[1].download_button(
    "CSV",
    view.loc[target].to_csv(index_label="msno").encode("utf-8-sig"),
    "risk_members.csv",
    icon=":material/download:",
    width="stretch",
)
diag_label = "상세 진단 (1명)" if len(target) == 1 else "상세 진단 (1명 체크)"
if row2[2].button(diag_label, width="stretch", disabled=len(target) != 1, help="표에서 회원 1명만 체크하면 활성화됩니다"):
    st.session_state["msno"] = target[0]
    st.switch_page(PAGES["회원 상세 진단"])
if row2[3].button(
    f"리텐션 캠페인 실행 ({len(target):,}명)",
    type="primary",
    icon=":material/bolt:",
    width="stretch",
    disabled=not target,
    help="선택된 회원을 앱 푸시 · 이메일 · 쿠폰 발송 단계로 넘깁니다",
):
    st.session_state["picked"] = target
    st.switch_page(PAGES["리텐션 액션"])