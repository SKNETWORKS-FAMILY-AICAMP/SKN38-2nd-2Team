"""리텐션 캠페인: 대상(위험도 · 주요 이탈 원인 · 발송 타이밍) → 메시지(채널 · 톤 · 혜택) 생성 · 수정 → 점검 → 발송(기록) · 발송 이력
원인 = 회원별 SHAP 상위 변수 기반 이탈 원인 묶음 (core.CAUSE) / 메시지 = app/ai_message.py / 발송 = results/{데이터}/send_log.json 기록
"""
from html import escape

import pandas as pd
import streamlit as st
from app import ai_message as AI
from app import core

D = core.get()
R = core.reasons(D["data"], D["name"])
R["tier"] = core.tier(D, D["p_te"].loc[R.index].values)
WHEN = ["즉시 발송", "만료 7일 전", "만료 3일 전", "미청취 14일 경과"]
TIMING = {"즉시": "즉시 발송", "만료 D-7": "만료 7일 전", "만료 D-3": "만료 3일 전"}
CH_MAP = {"앱 푸시": "앱 푸시", "이메일": "이메일", "알림톡": "카카오 알림톡", "문자": "문자(SMS/LMS)"}
REV_CH = {v: k for k, v in CH_MAP.items()}
CHS = list(CH_MAP.keys())

VALUE = 0.20 * 149 * 6
money = lambda v: f"NT${v:,.0f}"
GUIDE = {
    "auto": ("만료 안내 및 자동갱신 유도", "자동갱신 해지 방어"),
    "gap": ("취향 추천으로 재청취 유도", "청취 공백 해소"),
    "drop": ("신곡 · 플레이리스트로 청취 회복", "청취량 회복"),
    "cancel": ("해지 사유 확인 및 요금제 제안", "재해지 방지"),
    "plan": ("장기 요금제 전환 유도", "단기 이탈 방지"),
    "pay": ("자동결제 등록 유도", "결제 누락 방지"),
    "price": ("저가 요금제 안내", "가격 부담 완화"),
    "tenure": ("핵심 기능 안내로 정착 유도", "초기 이탈 방지"),
    "etc": ("신규 콘텐츠 소식", "관심 환기"),
}
SHORT = {"tx_cnt": "결제횟수", "secs_30d_sum": "최근청취", "days_since_last_log": "미청취일수", "daily_plan_price": "하루요금"}

core.header("리텐션 액션", "리텐션 액션 추천", "주요 이탈 원인 · 채널 · 메시지 · 혜택 · 발송")

# ── 발송 대상 및 조건 설정 ──
picked = st.session_state.get("picked", [])
preset = st.session_state.pop("camp_preset", None)
if preset:
    st.toast(f"시뮬레이션 조건 적용됨 (상위 {preset['pct']:.1f}% · 1인당 비용 NT${preset['cost']})", icon="🎯")

with core.controls("act", "발송 대상 · 조건 설정"):
    with st.container(horizontal=True, gap="medium", vertical_alignment="bottom"):
        tiers = st.segmented_control(
            "위험 등급",
            ["고위험", "중위험", "저위험", "전체"],
            default=["전체"],
            selection_mode="multi",
        )
        if not tiers:
            st.info("상단에서 [위험 등급]을 하나 이상 선택해 주세요.")
            st.stop()
        sel = ["고위험", "중위험", "저위험"] if "전체" in tiers else tiers
        T = R[R["tier"].isin(sel)]
        cnt = T.groupby("cause").size().sort_values(ascending=False)
        keys = (["picked"] if len(picked) else []) + list(cnt.index)
        if not keys:
            st.info("선택한 위험도에 해당하는 회원이 없습니다.")
            st.stop()

        cause_sel = st.selectbox(
            "주요 이탈 원인",
            keys,
            index=0,
            width=340,
            format_func=lambda k: f"선택 회원 · {len(picked):,}명" if k == "picked"
            else f"{core.ACTION[k][0]} · {cnt[k]:,}명",
        )
        if cause_sel == "picked":
            Sp = core.contrib(D, D["X_te"].loc[picked])
            top3 = pd.DataFrame(Sp.columns.values[(-Sp.values).argsort(1)[:, :3]], index=Sp.index, columns=["r1", "r2", "r3"])
            members = top3.assign(
                cause=top3["r1"].map(lambda c: core.CAUSE.get(c, "etc")),
                tier=core.tier(D, D["p_te"].loc[picked].values),
            )
            cause = members["cause"].mode().iloc[0]
        else:
            cause = cause_sel
            members = T[T["cause"] == cause]
        name, act, when0, chan = core.ACTION[cause]

        rec_when = TIMING.get(when0, "즉시 발송")
        when = st.selectbox(
            "발송 타이밍",
            WHEN,
            index=WHEN.index(rec_when),
            width=270,
            format_func=lambda w: f"{w} (권장)" if w == rec_when else w,
            help="선택한 주요 이탈 원인에 맞춰 최적 발송 타이밍이 자동 추천됩니다.",
        )

    with st.container(horizontal=True, gap="medium", vertical_alignment="bottom"):
        def_ch = REV_CH.get(chan, "앱 푸시")
        ch_short = st.segmented_control("발송 채널", CHS, selection_mode="multi", default=[def_ch]) or []
        ch = [CH_MAP[x] for x in ch_short]

        tone_list = list(AI.TONE)
        tone = st.selectbox("메시지 톤", tone_list, index=0, width=210)
        ben = st.selectbox(
            "제공 혜택",
            list(AI.BENEFIT),
            width=230,
            index=list(AI.BENEFIT).index("다음 결제 1개월 할인") if sel == ["고위험"] else 0,
            help="정책: 1개월 요금 상당 이하 · 고위험군만 유료 혜택 권장",
        )
        gen_click = st.button(
            "메시지 생성",
            key="gen_btn",
            type="primary",
            icon=":material/auto_awesome:",
            disabled=not ch,
            width=200,
        )

# ── 메시지 생성 재료: 대상 묶음 특성 (유지 회원 평균 대비) ──
why = pd.concat([members[c] for c in ("r1", "r2", "r3")]).value_counts().head(4)
keep = D["X_tr"][D["y_tr"] == 0]
Xm = D["X_te"].loc[members.index]
facts = [
    f"{core.label(c)}: 대상 평균 {core.fmt(c, Xm[c].mean())} / 유지 회원 평균 {core.fmt(c, keep[c].mean())}"
    for c in why.index if c in Xm
]
scope_name = "선택 회원" if cause_sel == "picked" else " · ".join(sel)
ctx = {
    "cause": cause,
    "cause_name": name,
    "action": act,
    "tier": scope_name,
    "n": len(members),
    "facts": facts,
    "channels": ch,
    "tone": tone,
    "benefit": ben,
}
setting = (cause_sel, tuple(sel), when, tuple(ch), tone, ben)
G = st.session_state.get("gen")
if G and G["setting"] != setting:
    G = st.session_state["gen"] = None


def generate():
    seed = (G["seed"] + 1) if G else 0
    with st.spinner("메시지 생성 중..."):
        msg, src = AI.generate(ctx, seed)
    st.session_state.update(gen={"setting": setting, "msg": msg, "src": src, "seed": seed}, edit=False)
    return st.session_state["gen"]


if gen_click and ch:
    G = generate()

n = len(members)
ids = members.index.tolist()
ch_cost = sum(core.CHANNEL[c][2] for c in ch)

c1, c2 = st.columns(2)
# ── 메시지 추천 ──
with c1, core.card("draft"):
    core.head("메시지 추천", "선택 조건 기반 발송 문안 제안 및 편집")
    texts = []
    if not ch:
        st.markdown(core.alert("warn", "발송 채널 미선택", "상단에서 발송 채널(앱 푸시·이메일 등)을 하나 이상 선택해 주세요."), unsafe_allow_html=True)
    elif not G:
        st.markdown(core.alert("info", "메시지 생성 대기", "상단 조건과 메시지 톤을 확인한 뒤 우측 [메시지 생성] 버튼을 눌러주세요."), unsafe_allow_html=True)
    else:
        edit = st.session_state.get("edit", False)
        for k in ch:
            m = G["msg"].get(k, {"제목": "", "본문": ""})
            if edit:
                key = f"{k}_{G['seed']}"
                m = {
                    "제목": st.text_input(f"{k} 제목", m["제목"], key=f"t_{key}"),
                    "본문": st.text_area(f"{k} 본문", m["본문"], key=f"b_{key}", height=150 if k == "이메일" else 80),
                }
                G["msg"][k] = m
            else:
                st.markdown(
                    f'<div class="msgbox"><div class="l">생성된 메시지 ({escape(k)})</div><div class="t">{escape(m["제목"])}</div>'
                    f'<div class="b">{escape(m["본문"]).replace(chr(10), "<br>")}</div></div>',
                    unsafe_allow_html=True,
                )
            texts += [m["제목"], m["본문"]]
        b1, b2, _ = st.columns([1.35, 1.25, 0.8], gap="small")
        if b1.button("메시지 재생성", icon=":material/refresh:", width="stretch"):
            generate()
            st.rerun()
        if b2.button("수정 완료" if edit else "내용 수정", icon=":material/check:" if edit else ":material/edit:", width="stretch"):
            st.session_state["edit"] = not edit
            st.rerun()
        st.caption(f"생성 방식: {G['src']}")

# ── 발송 점검 및 실행 ──
with c2, core.card("send"):
    core.head("발송 점검 및 실행", "발송 대상 인원 · 예상 비용 확인 및 캠페인 실행")
    free = "앱 푸시 무료" if ch_cost == 0 else "채널 비용"
    est_save = int(round(n * 0.20))
    st.markdown(
        f'<div class="sumbox"><div><div class="l">발송 대상 인원</div><div class="v">{n:,}명<small style="color:{core.INK}">'
        f'예상 방어 {est_save:,}명</small></div></div><div><div class="l">총 예상 비용</div><div class="v">{money(n * ch_cost)}'
        f'<small>{free}</small></div></div></div>',
        unsafe_allow_html=True,
    )
    checks = [(t_, ok) for t_, ok in AI.check(texts, ben) if ok is not None] if G else []
    if checks:
        st.markdown(
            '<div style="margin-bottom:10px">'
            + " ".join(core.badge(("✓ " if ok else "✕ ") + t_, core.GREEN if ok else core.RED) for t_, ok in checks)
            + "</div>",
            unsafe_allow_html=True,
        )
    with st.container(border=True):
        reviewed = st.checkbox(
            f"담당자 최종 검토 완료 (발송 채널: {', '.join(ch) or '-'} · {when})",
            disabled=not G,
            key=f"rev_{G['seed'] if G else 'x'}",
        )
    ok_all = bool(G) and reviewed and all(ok for _, ok in checks)
    if st.button(f"메시지 발송하기 ({n:,}명)", type="primary", icon=":material/bolt:", disabled=not ok_all, width="stretch"):
        st.session_state["confirm"] = setting
    if AI.BENEFIT_COST[ben]:
        st.caption(f"혜택 비용 별도: 사용 회원 1명당 {money(AI.BENEFIT_COST[ben])}")
    if ok_all and st.session_state.get("confirm") == setting:
        with st.container(key="card_confirm"):
            st.markdown(
                core.alert(
                    "warn",
                    "발송 확인",
                    f"<b>{name}</b> · {scope_name} <b>{n:,}명 전체 발송</b><br>"
                    f"채널: {', '.join(ch)} · 시점: {when} · 혜택: {ben}",
                ),
                unsafe_allow_html=True,
            )
            y_, n_ = st.columns(2)
            if y_.button("발송 확정", type="primary", width="stretch"):
                AI.send({
                    "원인 묶음": name,
                    "대상": scope_name,
                    "대상 위험도": scope_name,
                    "발송 시점": when,
                    "대상 수": n,
                    "채널": ", ".join(ch),
                    "톤": tone,
                    "혜택": ben,
                    "생성 방식": G["src"],
                    "메시지": G["msg"],
                    "회원": ids,
                })
                st.session_state.update(gen=None, confirm=None, sent=f"{name} {n:,}명 발송 요청 등록")
                st.rerun()
            if n_.button("취소", width="stretch"):
                st.session_state["confirm"] = None
                st.rerun()

if "sent" in st.session_state:
    st.toast(st.session_state.pop("sent"), icon="✅")
core.gap()

c3, c4 = st.columns(2)
# ── 원인별 대상 분포 ──
with c3, core.card("who"):
    core.head("원인별 대상 분포", f"{' · '.join(sel)} 기준 주요 이탈 원인별 대상 인원")
    tot = cnt.sum()
    st.markdown(
        "".join(
            f'<div class="dist{" top" if i == 0 else ""}"><span>{core.ACTION[k][0]}</span><span class="n">{v:,}명</span>'
            f'<div class="track" style="margin:0"><div class="fill" style="width:{v / cnt.max() * 100:.1f}%;background:{core.BRAND}">'
            f'</div></div><span class="r">{v / tot:.1%}</span></div>'
            for i, (k, v) in enumerate(cnt.items())
        ),
        unsafe_allow_html=True,
    )

# ── 발송 추천 가이드 ──
with c4, core.card("guide"):
    core.head("발송 추천 가이드", f"{name} 권장 발송 기준 및 기대 효과")
    tc = members["tier"].value_counts()
    offer = " / ".join(
        f"{t} {core.OFFER[t].replace('다음 결제 ', '') or '메시지만'}"
        for t in ("고위험", "중위험", "저위험")
        if tc.get(t, 0)
    )
    ev = D["p_te"].loc[members.index].mean() * VALUE
    net_per_user = ev - ch_cost - AI.BENEFIT_COST[ben]
    it = lambda t, d: f'<div class="it"><span>{t}</span><b>{d}</b></div>'
    st.markdown(
        f'<div class="guide"><div>{core.badge("권장 발송 기준", core.CYAN)}'
        + it("추천 발송 타이밍", rec_when)
        + it("추천 발송 채널", f"{chan} (건당 {money(core.CHANNEL[chan][2])})")
        + it("추천 메시지 방향", GUIDE[cause][0])
        + it("추천 혜택", offer)
        + f'</div><div>{core.badge("기대 효과 · 비용 효율", core.GREEN)}'
        + it("이탈 원인 해소", GUIDE[cause][1])
        + it("1인당 기대 회복 가치", f"{money(ev)} (이탈 확률 × 20% 회복 × 6개월)")
        + it("1인당 예상 순이익", f"{money(net_per_user)} (기대 가치 − 채널·혜택 비용)")
        + it("핵심 근거 변수", " · ".join(f"{SHORT.get(c, core.label(c))}({v / n:.0%})" for c, v in why.head(3).items()))
        + "</div></div>",
        unsafe_allow_html=True,
    )
core.gap()

# ── 발송 이력 ──
with core.card("log"):
    log = AI.load()
    core.head(f"발송 이력 ({len(log)}건)")
    if log:
        cols = ["발송 시각", "대상 위험도", "원인", "발송 시점", "대상 수", "채널", "톤", "혜택", "생성 방식", "상태"]
        L = pd.DataFrame(log).iloc[::-1].rename(columns={"원인 묶음": "원인"})
        L["대상 위험도"] = L.get("대상 위험도", L.get("대상")).fillna(L.get("대상"))
        L = L.reindex(columns=cols).fillna("-")
        cell = {
            "채널": lambda v: " ".join(core.badge(c.strip(), core.CYAN) for c in str(v).split(",")),
            "상태": lambda v: core.badge(str(v).split(" (")[0], core.CYAN),
            "생성 방식": lambda v: str(v).split(" (")[0],
            "대상 수": lambda v: f"{int(v):,}" if v != "-" else v,
        }
        body = "".join(
            "<tr>" + "".join(f"<td>{cell.get(c, escape)(r[c]) if c in cell else escape(str(r[c]))}</td>" for c in cols) + "</tr>"
            for _, r in L.head(20).iterrows()
        )
        st.markdown(f'<table class="htbl"><tr>{"".join(f"<th>{c}</th>" for c in cols)}</tr>{body}</table>', unsafe_allow_html=True)
    else:
        st.caption("아직 발송 기록 없음")