"""리텐션 액션: 위험 회원을 1순위 원인별로 묶음 → 원인별 대책 → 메시지 생성 · 수정 → 발송 전 점검 → 발송(기록) · 발송 이력
원인 = 회원별 SHAP 1순위 변수의 원인 묶음 (core.CAUSE) / 메시지 = app/ai_message.py (Claude 연결 시 AI 생성, 아니면 규칙 기반)
발송 = results/{데이터}/send_log.json 에 기록 (푸시·이메일 시스템 미연동 → 실제 전송 없음)
"""
import pandas as pd
import streamlit as st
from app import ai_message as AI
from app import core

D = core.get()
X, _, tiers = core.prediction_population(D["data"], D["name"])
R = core.reasons(D["data"], D["name"])
R["tier"] = tiers.loc[R.index]

core.header("리텐션 액션", "원인별 리텐션 액션 · 메시지 발송",
            "위험 회원을 주요 이탈 원인별로 묶고, 묶음별 대책 → 메시지 생성 · 검토 → 발송까지 진행", "💡 예측 → 행동",
            nxt="발송 범위 · 예산 → 캠페인 예산")

# ── 상단 바: 대상 · 원인 · 메시지 설정 ──
picked = [m for m in st.session_state.get("picked", []) if m in R.index]
with core.controls("act", "⚙️ 대상 · 메시지 설정"):
    b = st.columns([1.3, 2, 1.5, 1, 1.1], vertical_alignment="bottom")
    scope = b[0].segmented_control("대상 위험도", ["고위험", "중위험 이상"], default="중위험 이상") or "중위험 이상"
    T = R[R["tier"] == "고위험"] if scope == "고위험" else R
    cnt = T.groupby("cause").size().sort_values(ascending=False)
    keys = (["picked"] if len(picked) else []) + list(cnt.index)
    cause_sel = b[1].selectbox("원인 묶음", keys, format_func=lambda k: f"☑ 목록에서 넘겨받은 회원 {len(picked):,}명" if k == "picked"
                               else f"{core.ACTION[k][0]} · {cnt[k]:,}명")
    ch = b[2].pills("채널", ["앱 푸시", "이메일"], selection_mode="multi", default=["앱 푸시", "이메일"]) or []
    tone = b[3].selectbox("톤", list(AI.TONE))
    ben = b[4].selectbox("혜택 범위", list(AI.BENEFIT), index=1, help="정책상 제공 가능한 혜택만 선택 가능 (최대 1개월 할인)")
core.gap()

if cause_sel == "picked":  # 넘겨받은 회원: 원인 직접 계산 → 가장 많은 원인
    Sp = core.contrib(D, X.loc[picked])
    top3 = pd.DataFrame(Sp.columns.values[(-Sp.values).argsort(1)[:, :3]], index=Sp.index, columns=["r1", "r2", "r3"])
    members = top3.assign(cause=top3["r1"].map(lambda c: core.CAUSE.get(c, "etc")),
                          tier=tiers.loc[picked])
    cause = members["cause"].mode().iloc[0]
else:
    cause = cause_sel
    members = T[T["cause"] == cause]
if not cause or members.empty:
    st.info("선택한 범위에 리텐션 대상이 없습니다.")
    st.stop()
name, act, when, chan, cost = core.ACTION[cause]

c1, c2 = st.columns([1, 1.25])
# ── ① 원인별 대상 수 ──
with c1, core.card("who"):
    core.title("① 원인별 대상", f"{scope} 예측 대상 {len(T):,}명 · 회원마다 가장 큰 이탈 이유 1개로 분류")
    mx = cnt.max()
    st.markdown("".join(core.bar(("<b>▶ " if k == cause else "") + core.ACTION[k][0] + ("</b>" if k == cause else ""),
                                 f"{n:,}명 (고위험 {int((T.loc[T['cause'] == k, 'tier'] == '고위험').sum()):,})",
                                 n / mx, core.CYAN if k == cause else core.CYAN_L) for k, n in cnt.items()),
                unsafe_allow_html=True)
    st.caption("위 설정의 '원인 묶음'을 바꾸면 오른쪽 대책·아래 메시지가 바뀜")

# ── ② 대책 ──
with c2, core.card("plan"):
    core.title(f"② 대책 · {name}", f"대상 {len(members):,}명")
    why = pd.concat([members[c] for c in ("r1", "r2", "r3")]).value_counts().head(4)
    st.markdown(f'''<table style="width:100%;border:none;font-size:.95rem">
<tr><td style="border:none;color:{core.GRAY};width:5.5rem">대책</td><td style="border:none;font-weight:700">{act}</td></tr>
<tr><td style="border:none;color:{core.GRAY}">시점</td><td style="border:none">{when}</td></tr>
<tr><td style="border:none;color:{core.GRAY}">채널 · 비용</td><td style="border:none">{chan} · 비용 {cost}</td></tr>
<tr><td style="border:none;color:{core.GRAY}">근거</td><td style="border:none">'''
                + " ".join(core.badge(f"{core.label(c)} {n / len(members):.0%}", core.RED if i < 2 else core.AMBER)
                           for i, (c, n) in enumerate(why.items()))
                + f'''<div style="color:{core.GRAY};font-size:.82rem;margin-top:.3rem">이 묶음 회원의 이탈 이유 1~3순위에 나온 비율</div></td></tr>
</table>''', unsafe_allow_html=True)
    tc = members["tier"].value_counts()
    st.markdown(" ".join(core.badge(f"{t} {tc.get(t, 0):,}명", core.tier_color(t)) for t in ("고위험", "중위험") if tc.get(t, 0)) +
                f'<div class="note">고위험은 쿠폰 등 비용 큰 대응까지, 중위험은 안내·추천 같은 저비용 대응 위주</div>',
                unsafe_allow_html=True)
core.gap()


# ── 메시지 생성 재료: 대상 묶음의 특성 (저위험 회원 평균 대비) ──
keep = X.loc[tiers.eq("저위험")]
Xm = X.loc[members.index]
facts = [f"{core.label(c)}: 대상 평균 {core.fmt(c, Xm[c].mean())} / 저위험 회원 평균 {core.fmt(c, keep[c].mean())}"
         for c in why.index if c in Xm]
scope_name = "선택 회원" if cause_sel == "picked" else scope
ctx = {"cause": cause, "cause_name": name, "action": act, "tier": scope_name, "n": len(members), "facts": facts,
       "channels": ch, "tone": tone, "benefit": ben}
setting = (D["data"], cause_sel, scope, tuple(picked), tuple(ch), tone, ben)
G = st.session_state.get("gen")
if G and G["setting"] != setting:  # 설정이 바뀌면 이전 메시지는 버림
    G = st.session_state["gen"] = None

c3, c4 = st.columns([1.25, 1])
# ── ③ 메시지 생성 · 수정 ──
with c3, core.card("draft"):
    core.title("③ 메시지 생성 · 검토", f"{name} 묶음 · {tone} · 혜택 {ben}")
    if not ch:
        st.info("채널을 1개 이상 선택하세요.")
    b1, b2, _ = st.columns([1, 1, 2])
    if b1.button("메시지 생성", type="primary", disabled=not ch, width="stretch") or (
            G and b2.button("다시 생성", width="stretch")):
        seed = (G["seed"] + 1) if G else 0
        with st.spinner("메시지 생성 중..."):
            msg, src = AI.generate(ctx, seed)
        G = st.session_state["gen"] = {"setting": setting, "msg": msg, "src": src, "seed": seed}
    if not G:
        st.markdown(core.alert("info", "메시지 미생성", "위 설정(원인 묶음 · 채널 · 톤 · 혜택) 확인 후 [메시지 생성]"),
                    unsafe_allow_html=True)
        texts = []
    else:
        st.caption(f"생성 방식: {G['src']} · 생성 후 직접 수정 가능 · 개인 정보 없이 묶음 특성만 사용")
        texts = []
        for k in ch:
            m, key = G["msg"].get(k, {"제목": "", "본문": ""}), f"{k}_{G['seed']}"
            st.markdown(f"**{'📱 앱 푸시' if k == '앱 푸시' else '✉️ 이메일'}**")
            t_ = st.text_input("제목", m["제목"], key=f"t_{key}")
            b_ = st.text_area("본문", m["본문"], key=f"b_{key}", height=90 if k == "앱 푸시" else 170)
            G["msg"][k] = {"제목": t_, "본문": b_}
            texts += [t_, b_]

# ── ④ 발송 전 점검 → 발송 ──
n = len(members)
n_exp, n_ctl = n - n // 2, n // 2


with c4, core.card("send"):
    core.title("④ 발송 전 점검 → 발송")
    checks = AI.check(texts, ben) if G else []
    reviewed = st.checkbox("담당자 최종 검토 완료", disabled=not G, key=f"rev_{G['seed'] if G else 'x'}")
    rows = [(t_, ok if ok is not None else reviewed) for t_, ok in checks]
    st.markdown("".join(f'<div style="margin:.4rem 0">{core.badge("통과", core.GREEN) if ok else core.badge("수정 필요", core.RED)}'
                        f' {t_}</div>' for t_, ok in rows) or f'<div style="color:{core.GRAY}">메시지 생성 후 자동 점검</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="note">무작위 반반: 실험군 {n_exp:,}명 발송 · 대조군 {n_ctl:,}명 미발송 → '
                '30일 뒤 재구독률 차이 = 메시지 효과</div>', unsafe_allow_html=True)
    ok_all = bool(G) and all(ok for _, ok in rows)
    if st.button(f"발송하기 ({n_exp:,}명)", type="primary", disabled=not ok_all, width="stretch"):
        st.session_state["confirm"] = setting
    st.caption("점검 항목 모두 통과 시 활성화 · 발송 = 발송 기록 등록 (푸시·이메일 시스템 연동 전)")
    if ok_all and st.session_state.get("confirm") == setting:  # 발송 확인 단계
        with st.container(key="card_confirm"):
            st.markdown(core.alert("warn", "발송 확인", f"<b>{name}</b> 묶음 · {scope_name} {n:,}명 → 실험군 <b>{n_exp:,}명 발송</b> · "
                                   f"대조군 {n_ctl:,}명 미발송<br>채널: {', '.join(ch)} · 혜택: {ben}"), unsafe_allow_html=True)
            y_, n_ = st.columns(2)
            if y_.button("발송 확정", type="primary", width="stretch"):
                AI.send({"원인 묶음": name, "대상": scope_name, "대상 수": n, "실험군 발송": n_exp, "대조군": n_ctl,
                         "채널": ", ".join(ch), "톤": tone, "혜택": ben, "생성 방식": G["src"], "메시지": G["msg"]})
                st.session_state.update(gen=None, confirm=None, sent=f"{name} 묶음 {n_exp:,}명 발송 요청 등록")
                st.rerun()
            if n_.button("취소", width="stretch"):
                st.session_state["confirm"] = None
                st.rerun()

if "sent" in st.session_state:
    st.toast(st.session_state.pop("sent"), icon="✅")

# ── 발송 이력 ──
core.gap()
with core.card("log"):
    log = AI.load()
    core.title("발송 이력", f"{len(log)}건 · results/{D['data'].rsplit('.', 1)[0]}/send_log.json")
    if log:
        st.dataframe(pd.DataFrame(log).drop(columns=["메시지"]).iloc[::-1], hide_index=True, width="stretch")
    else:
        st.caption("아직 발송 기록 없음")
