"""위험 회원 목록: 이탈 확률 순 · 필터(위험도 · 조치 상태 · 자동갱신 · 원인 · ID) · 선택 조건 · CSV · 선택 회원 → 상세 진단 / 리텐션 캠페인
표 변수 = SHAP 상위 중 운영자가 바로 읽는 값 (자동갱신 · 30일 청취 · 미청취 일수 · 결제 횟수) / 조치 상태 = send_log 회원 ID
"""
import pandas as pd
import streamlit as st
from app import ai_message as AI
from app import core

D = core.get()
X, p = D["X_te"], D["p_te"]
R = core.reasons(D["data"], D["name"])
PAGES = st.session_state["pages"]
STATE = {"발송 완료": ("#E3F6EC", "#0F7A4C"), "대조군": ("#E6F0FD", core.INK), "미조치": ("#FDECEF", "#C8294D")}
TIER = {"고위험": core.RED, "중위험": core.AMBER, "저위험": "#14B8A6"}
COLS = [c for c in (core.col(X, *core.ROLE["auto"]), core.col(X, "secs_30d_sum", "secs_all"), core.col(X, *core.ROLE["gap"]),
                    core.col(X, *core.ROLE["tx"])) if c]


def state(index):
    s = pd.Series("미조치", index=index)
    for r in AI.load():
        s[s.index.isin(r.get("대조 회원", []))] = "대조군"
        s[s.index.isin(r.get("회원", []))] = "발송 완료"
    return s


def plan(k, t):
    """추천 대응 = 채널 아이콘 + 원인별 메시지 (괄호 설명 제외) + 고위험 쿠폰"""
    if pd.isna(k) or t == "저위험":
        return ""
    _, msg, _, ch = core.ACTION[k]
    return f"{core.CHANNEL[ch][0]} {msg.split(' (')[0]}" + (" + 🎟️ 1개월 할인" if core.OFFER[t] else "")


df = pd.DataFrame({"이탈 확률": p * 100, "위험도": core.tier(D, p.values)}, index=X.index)
for c in COLS:
    df[core.label(c)] = X[c].map(lambda v, c=c: core.fmt(c, v))
cause = R["cause"].reindex(df.index)
df["원인"] = cause.map(lambda k: core.ACTION[k][0] if pd.notna(k) else "")
df["추천 대응"] = [plan(k, t) for k, t in zip(cause, df["위험도"])]
df["조치 상태"] = state(df.index)
df = df.sort_values("이탈 확률", ascending=False)

n = df["위험도"].value_counts()
core.header("위험 회원 목록", "이탈 위험 회원 목록",
            f"대상 요약: 고위험 {n.get('고위험', 0):,}명 · 중위험 {n.get('중위험', 0):,}명 · 저위험 {n.get('저위험', 0):,}명")

with core.controls("risk", "필터"):
    f = st.columns([1.9, 1.3, .9, 1.6, 1.2], vertical_alignment="bottom")
    tiers = f[0].segmented_control("위험도", ["고위험", "중위험", "저위험", "전체"], default="고위험") or "전체"
    states = f[1].multiselect("조치 상태", list(STATE), placeholder="전체")
    auto = COLS[0] if COLS and core.LABEL.get(COLS[0], ("", ""))[1] == "b" else None
    a = f[2].selectbox("자동갱신", ["전체", "켬", "끔"]) if auto else "전체"
    causes = f[3].multiselect("원인", [v[0] for k, v in core.ACTION.items() if (cause == k).any()], placeholder="전체")
    find = f[4].text_input("회원 ID 검색", placeholder="앞 몇 글자")
    row2 = st.columns([3.4, 1, 1.1, 1.7], vertical_alignment="center")

view = df if tiers == "전체" else df[df["위험도"] == tiers]
if states:
    view = view[view["조치 상태"].isin(states)]
if a != "전체":
    view = view[X.loc[view.index, auto].ge(0.5) == (a == "켬")]
if causes:
    view = view[view["원인"].isin(causes)]
if find:
    view = view[view.index.str.startswith(find)]
core.gap()

with core.card("list"):
    show = view.drop(columns="원인").head(1000).reset_index(names="회원 ID")
    show["회원 ID"] = show["회원 ID"].map(core.short)
    sty = (show.style.map(lambda v: f"background-color:{TIER[v]};color:#fff;font-weight:700", subset=["위험도"])
           .map(lambda v: f"background-color:{STATE[v][0]};color:{STATE[v][1]};font-weight:600", subset=["조치 상태"]))
    ev = st.dataframe(sty, hide_index=True, on_select="rerun", selection_mode="multi-row", height=565, key="risk_tbl",
                      column_config={"이탈 확률": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100, width="medium"),
                                     "추천 대응": st.column_config.TextColumn(width="large")})
    st.caption(f"총 {len(view):,}명" + (" · 상위 1,000명 표시 (전체는 CSV)" if len(view) > 1000 else ""))

picked = list(view.index[ev.selection.rows])
target = picked or list(view.index)
st.session_state["picked"] = picked

# ── 필터 바 2줄: 선택된 조건 · CSV · 다음 단계 (표 선택 반영 후 채움) ──
cond = [f"위험도: {tiers}"] + [f"조치: {s}" for s in states] + ([f"자동갱신: {a}"] if a != "전체" else []) \
    + [f"원인: {c}" for c in causes] + ([f"ID: {find}…"] if find else []) + ([f"선택 회원: {len(picked):,}명"] if picked else [])
row2[0].markdown('<div class="chips">선택된 조건:' + "".join(f'<span class="chip">{c}</span>' for c in cond) + "</div>",
                 unsafe_allow_html=True)
row2[1].download_button("CSV", view.loc[target].to_csv(index_label="msno").encode("utf-8-sig"), "risk_members.csv",
                        icon=":material/download:", width="stretch")
if row2[2].button("상세 진단", width="stretch", disabled=len(target) != 1, help="회원 1명 선택 시 활성화"):
    st.session_state["msno"] = target[0]
    st.switch_page(PAGES["회원 상세 진단"])
if row2[3].button(f"리텐션 캠페인 실행 ({len(target):,}명)", type="primary", icon=":material/bolt:", width="stretch",
                  disabled=not target, help="앱 푸시 · 이메일 · 쿠폰 발송 대상으로 넘김"):
    st.session_state["picked"] = target
    st.switch_page(PAGES["리텐션 액션"])
