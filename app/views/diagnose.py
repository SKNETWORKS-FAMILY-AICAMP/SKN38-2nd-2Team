"""회원 상세 진단: 개별 회원의 이탈 위험 요약 · 유지 회원 비교 · 최근 청취 추이 · 맞춤 실행 처방
상단 바 = 회원 선택 + 주요 변수 값 바꿔 보기 (What-If 시뮬레이션, 변경 시 즉시 재예측)
진입: 사이드바 메뉴 / 위험 회원 목록의 [상세 진단] / URL ?msno=회원ID
"""
from html import escape
import numpy as np
import pandas as pd
import streamlit as st
from app import core

D = core.get()
X_te, p_te = D["X_te"], D["p_te"]

# ── 회원 후보 풀 구성 ──
TIER = pd.Series(core.tier(D, p_te.values), index=p_te.index)
pool = []
for t_ in ["고위험", "중위험", "저위험"]:
    s_ = p_te[TIER == t_].sort_values(ascending=False)
    pool += s_.index[np.linspace(0, len(s_) - 1, min(100, len(s_))).astype(int)].tolist()
risky = p_te[TIER != "저위험"]
qp = st.query_params.get("msno")
if qp in p_te.index and qp != st.session_state.get("msno"):
    st.session_state["msno"] = qp
cur = st.session_state.get("msno", (risky - 0.85).abs().idxmin())
opts = list(dict.fromkeys([cur] + st.session_state.get("picked", []) + pool))

EDIT = [c for c in (core.col(X_te, *core.ROLE[k]) for k in ("gap", "listen14", "cancel", "plan", "auto")) if c]
q = D["X_tr"][EDIT].quantile([0, .99])

# ── 헤더 ──
core.top("회원 상세 진단", "")
# ── 헤더 ──
title_slot = st.empty()

# ── 1단: 회원 선택 & What-If 시뮬레이션 ──
with core.controls("diag", "회원 선택 · 조건 시뮬레이션 (What-If)"):
    BOOL = [c for c in EDIT if core.LABEL.get(c, (c, "n"))[1] == "b"]
    NUM = [c for c in EDIT if c not in BOOL]
    top = st.columns([2.6] + [1.1] * len(BOOL) + [max(2.1 - len(BOOL) * 0.9, 0.5), 0.95], vertical_alignment="bottom")
    msno = top[0].selectbox(
        "진단 대상 회원",
        opts,
        index=opts.index(cur),
        format_func=lambda m: f"{core.short(m)}  ·  {p_te[m]:.0%}  ·  {TIER[m]}",
    )
    st.session_state["msno"] = msno
    st.query_params["msno"] = msno
    nonce = st.session_state.get("nonce", 0)
    row = X_te.loc[[msno]].copy()
    for c, col in zip(BOOL, top[1:]):
        v = row.at[msno, c]
        miss = pd.isna(v)
        pick = col.segmented_control(
            core.label(c) + (" (기록 없음)" if miss else ""),
            ["켬", "끔"],
            default=None if miss else ("켬" if v >= .5 else "끔"),
            key=f"{c}_{msno}_{nonce}",
        )
        if pick:
            row.at[msno, c] = float(pick == "켬")
    if top[-1].button("원래 값", icon=":material/refresh:", width="stretch"):
        st.session_state["nonce"] = nonce + 1
        st.rerun()

    for c, col in zip(NUM, st.columns(max(len(NUM), 1), gap="large")):
        v, kind = row.at[msno, c], core.LABEL.get(c, (c, "n"))[1]
        k = 3600 if kind == "h" else 1
        lo, hi = float(q.at[0, c]), float(max(q.at[.99, c], v if pd.notna(v) else 0))
        hi = hi if hi > lo else lo + 1
        miss = pd.isna(v)
        val = col.slider(
            core.label(c) + (" (시간)" if k > 1 else "") + (" · 기록 없음" if miss else ""),
            lo / k,
            hi / k,
            float((lo if miss else v) / k),
            format="%.1f" if k > 1 else "%.2f" if kind == "p" else "%.0f",
            key=f"{c}_{msno}_{nonce}",
        )
        if not (miss and val == lo / k):
            row.at[msno, c] = val * k

# ── 예측 및 핵심 원인 계산 ──
p, p0 = float(core.predict_rows(D, row)[0]), float(p_te[msno])
t = str(core.tier(D, np.array([p]))[0])
S = core.contrib(D, row).iloc[0].sort_values(key=abs, ascending=False)
changed = abs(p - p0) > 1e-9
avg = D["y_tr"].mean()

top_pos = S[S > 0].index.tolist()
primary_cause_key = core.CAUSE.get(top_pos[0], "etc") if top_pos else "etc"
primary_cause_name = core.ACTION[primary_cause_key][0] if top_pos else "특이 위험 요인 없음"

tier_c = core.tier_color(t)
title_slot.markdown(
    f'<div style="padding-bottom:.75rem;margin-bottom:.35rem;border-bottom:1.5px solid {core.LINE}">'
    f'<div class="h1" style="display:flex;flex-wrap:wrap;align-items:center;gap:.55rem">'
    f'<span>회원</span>'
    f'<span style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:1.25rem;'
    f'padding:.12rem .55rem;border-radius:7px;background:#EEF2F6;color:{core.NAVY};'
    f'border:1px solid {core.LINE};letter-spacing:.02em">{escape(core.short(msno))}</span>'
    f'<span>이탈 위험 진단</span>'
    f'<span style="display:inline-flex;align-items:center;padding:.18rem .65rem;border-radius:999px;'
    f'background:{tier_c};color:#fff;font-size:1.05rem;font-weight:700">'
    f'{escape(t)} {p:.0%}</span>'
    f'</div>'
    f'<div class="sub" style="margin-top:.3rem">개별 회원 이탈 요인 · 유지 회원 행동 비교 · 조건 변경 시뮬레이션</div>'
    f'</div>',
    unsafe_allow_html=True,
)
core.gap()

keep = D["X_tr"][D["y_tr"] == 0]
top4 = [c for c in S.index if c in row][:4]

# ── 본문 2열 독립 레이아웃 (좌: 요약 + 청취 추이 / 우: 행동 격차 + 맞춤 처방) ──
left_col, right_col = st.columns([1.0, 1.35], gap="medium")

with left_col:
    # 1) 이탈 위험 요약
    with core.card("prob"):
        core.title("이탈 위험 요약", "시뮬레이션 적용 결과" if changed else "현재 회원 상태 기준")
        rank = max((p_te >= p).mean(), .001)

        sim_badge = ""
        if changed:
            diff_pp = (p - p0) * 100
            diff_col = core.RED if p > p0 else core.GREEN
            diff_sign = "▲" if p > p0 else "▼"
            sim_badge = (
                f'<div style="margin-top:.45rem;padding:.2rem .55rem;border-radius:6px;'
                f'background:{"#FDEDF1" if p > p0 else "#E7F6EF"};color:{core.ink(diff_col)};'
                f'font-size:.8rem;font-weight:700;text-align:center">'
                f'{p0:.0%} → {p:.0%} ({diff_sign}{abs(diff_pp):.1f}%p)</div>'
            )

        tile = (
            f'background:#F8FAFC;border:1px solid {core.LINE};border-radius:10px;'
            f'padding:.6rem .75rem;display:flex;flex-direction:column;justify-content:center'
        )
        lbl_s = f'font-size:.76rem;font-weight:600;color:{core.GRAY};margin-bottom:.2rem'
        val_s = f'font-size:1.05rem;font-weight:800;color:{core.NAVY};line-height:1.25'

        st.markdown(
            f'<div style="display:grid;grid-template-columns:auto 1fr;align-items:center;'
            f'gap:1.5rem;margin-top:.4rem;padding:.15rem .3rem">'
            f'  <div style="display:flex;flex-direction:column;align-items:center">'
            f'    {core.donut(p, tier_c)}'
            f'    <div style="margin-top:.55rem">{core.badge(t, tier_c)}</div>'
            f'    {sim_badge}'
            f'  </div>'
            f'  <div style="display:grid;grid-template-columns:1fr 1fr;gap:.6rem">'
            f'    <div style="{tile}">'
            f'      <div style="{lbl_s}">구독 유지 확률</div>'
            f'      <div style="{val_s}">{1 - p:.0%}</div>'
            f'    </div>'
            f'    <div style="{tile}">'
            f'      <div style="{lbl_s}">위험 순위</div>'
            f'      <div style="{val_s}">상위 {rank:.1%}</div>'
            f'    </div>'
            f'    <div style="{tile};grid-column:1 / -1">'
            f'      <div style="{lbl_s}">1순위 이탈 원인</div>'
            f'      <div style="{val_s};color:{core.ink(tier_c)}">{escape(primary_cause_name)}</div>'
            f'    </div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    core.gap()

    # 2) 최근 청취 추이
    with core.card("hist"):
        core.title("최근 청취 추이", "만료일 기준 7 · 14 · 30일 활동")
        W = [w for w in (7, 14, 30) if f"secs_{w}d_sum" in X_te and f"secs_{w}d_mean" in X_te]
        if W:
            r = X_te.loc[msno]
            med = keep[[f"secs_{w}d_sum" for w in W]].median()
            days = lambda w: r[f"secs_{w}d_sum"] / r[f"secs_{w}d_mean"] if r[f"secs_{w}d_mean"] > 0 else 0
            rows = [
                ("청취 시간", [r[f"secs_{w}d_sum"] for w in W], lambda x: f"{x / 3600:.1f}h"),
                ("청취 일수", [days(w) for w in W], lambda x: f"{x:.0f}일"),
                ("청취일 평균", [r[f"secs_{w}d_mean"] for w in W], lambda x: f"{x / 3600:.1f}h"),
                ("유지 회원 청취", list(med.values), lambda x: f"{x / 3600:.1f}h"),
            ]
            body = ""
            for name, vals, f in rows:
                mx = max(max(vals), 1e-9)
                cells = "".join(
                    f'<td style="text-align:center"><span class="pill" style="background:rgba(19,159,214,'
                    f'{0.12 + 0.5 * max(v, 0) / mx:.2f})">{f(v)}</span></td>'
                    for v in vals
                )
                body += f"<tr><td>{name}</td>{cells}</tr>"
            st.markdown(
                '<table class="tbl"><tr><th></th>'
                + "".join(f'<th style="text-align:center">최근 {w}일</th>' for w in W)
                + f"</tr>{body}</table>",
                unsafe_allow_html=True,
            )
            if "secs_trend_14d" in X_te:
                now, prev = r.secs_14d_sum, r.secs_14d_sum - r.secs_trend_14d
                if prev > 0 and now < prev * .5:
                    st_bg, st_fg, st_lbl = "#FDEDF1", "#C8294D", "청취 급감"
                elif now > prev * 1.2:
                    st_bg, st_fg, st_lbl = "#E7F6EF", "#0F7A4C", "청취 증가"
                else:
                    st_bg, st_fg, st_lbl = "#EEF2F6", core.NAVY, "청취 유지"
                st.markdown(
                    f'<div style="margin-top:.75rem;padding:.55rem .85rem;border-radius:8px;'
                    f'background:{st_bg};color:{st_fg};font-size:.84rem;font-weight:600">'
                    f'{st_lbl} · 최근 14일 {now / 3600:.1f}h · 이전 14일 {prev / 3600:.1f}h</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("이 데이터에는 7·14·30일 청취 변수가 없습니다.")

with right_col:
    # 3) 유지 회원과의 행동 격차
    with core.card("cmp"):
        core.title("유지 회원과의 행동 격차", "이탈 영향 상위 4개 지표 vs 비이탈 회원 중앙값")
        rows_html = []
        for c in top4:
            v = row.at[msno, c]
            m = keep[c].median()
            is_risk = S[c] > 0
            is_bool = core.LABEL.get(c, (c, "n"))[1] == "b"

            s_color = core.RED if is_risk else core.CYAN
            tag_txt = "위험 상승" if is_risk else "위험 완화"
            tag_col = core.ink(core.RED) if is_risk else core.ink(core.CYAN)

            if is_bool:
                chip_bg = "#FDEDF1" if is_risk else "#E3F5FC"
                rows_html.append(
                    f'<div class="dcmp-item">'
                    f'<div class="dcmp-head"><b>{escape(core.label(c))}</b><span style="color:{tag_col};font-weight:700">{tag_txt}</span></div>'
                    f'<div class="dcmp-bool-row">'
                    f'<div class="dcmp-bool-box"><span class="dcmp-lbl">진단 회원</span>'
                    f'<span class="dcmp-chip" style="background:{chip_bg};color:{tag_col};">{escape(core.fmt(c, v))}</span></div>'
                    f'<span style="color:#CBD5E1;">vs</span>'
                    f'<div class="dcmp-bool-box"><span class="dcmp-lbl">유지 회원</span>'
                    f'<span class="dcmp-chip" style="background:#F1F5F9;color:#475569;">{escape(core.fmt(c, m))}</span></div>'
                    f'</div>'
                    f'</div>'
                )
            else:
                hi = max(float(D["X_tr"][c].quantile(.99)), 1e-9)
                v_num = float(v) if pd.notna(v) else 0.0
                m_num = float(m) if pd.notna(m) else 0.0
                s_w = min(max((v_num / hi) * 100, 2.0 if v_num > 0 else 0.0), 100.0)
                b_w = min(max((m_num / hi) * 100, 2.0 if m_num > 0 else 0.0), 100.0)

                rows_html.append(
                    f'<div class="dcmp-item">'
                    f'<div class="dcmp-head"><b>{escape(core.label(c))}</b><span style="color:{tag_col};font-weight:700">{tag_txt}</span></div>'
                    f'<div class="dcmp-row"><span class="dcmp-lbl">진단 회원</span>'
                    f'<div class="dcmp-track"><div class="dcmp-fill" style="width:{s_w:.1f}%;background:{s_color}"></div></div>'
                    f'<span class="dcmp-val">{escape(core.fmt(c, v))}</span></div>'
                    f'<div class="dcmp-row"><span class="dcmp-lbl">유지 회원</span>'
                    f'<div class="dcmp-track"><div class="dcmp-fill" style="width:{b_w:.1f}%;background:#94A3B8"></div></div>'
                    f'<span class="dcmp-val">{escape(core.fmt(c, m))}</span></div>'
                    f'</div>'
                )

        st.markdown(
            f'<style>'
            f'.dcmp-legend {{display:flex; flex-wrap:wrap; gap:1rem; font-size:.8rem; color:{core.GRAY}; margin-bottom:.65rem}}'
            f'.dcmp-legend span {{display:inline-flex; align-items:center; gap:.35rem}}'
            f'.dcmp-legend i {{width:10px; height:10px; border-radius:3px; display:inline-block}}'
            f'.dcmp-item {{margin-bottom:.75rem; padding-bottom:.65rem; border-bottom:1px solid #F1F5F9}}'
            f'.dcmp-item:last-child {{margin-bottom:0; padding-bottom:0; border-bottom:none}}'
            f'.dcmp-head {{display:flex; justify-content:space-between; font-size:.85rem; color:{core.NAVY}; margin-bottom:.32rem}}'
            f'.dcmp-row {{display:grid; grid-template-columns:4.8rem 1fr 4.4rem; align-items:center; gap:.55rem; margin:.18rem 0}}'
            f'.dcmp-lbl {{font-size:.76rem; color:{core.GRAY}; white-space:nowrap}}'
            f'.dcmp-track {{height:7px; background:#EEF2F6; border-radius:999px; overflow:hidden}}'
            f'.dcmp-fill {{height:100%; border-radius:999px}}'
            f'.dcmp-val {{font-size:.8rem; font-weight:700; color:{core.NAVY}; text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap}}'
            f'.dcmp-bool-row {{display:flex; align-items:center; gap:.75rem; margin-top:.15rem}}'
            f'.dcmp-bool-box {{display:inline-flex; align-items:center; gap:.45rem}}'
            f'.dcmp-chip {{display:inline-block; padding:.14rem .6rem; border-radius:6px; font-size:.78rem; font-weight:700}}'
            f'</style>'
            f'<div class="dcmp-legend">'
            f'<span><i style="background:{core.RED}"></i>진단 회원 (위험 상승)</span>'
            f'<span><i style="background:{core.CYAN}"></i>진단 회원 (위험 완화)</span>'
            f'<span><i style="background:#94A3B8"></i>유지 회원 중앙값</span>'
            f'</div>'
            f'{"".join(rows_html)}',
            unsafe_allow_html=True,
        )

    core.gap()

    # 4) 맞춤 실행 처방
    with core.card("act"):
        core.title("맞춤 실행 처방", "감지된 이탈 원인별 권장 메시지 · 채널 · 혜택")
        seen, rows = [], ""
        for c in top_pos:
            k = core.CAUSE.get(c, "etc")
            if k in seen:
                continue
            seen.append(k)
            name, msg, when, ch = core.ACTION[k]
            _, ch_color, _ = core.CHANNEL.get(ch, ("", core.CYAN, 0))
            ch_badge = core.badge(escape(ch), ch_color)
            msg_block = (
                f'<span style="display:inline-block;padding:.18rem .55rem;border-radius:6px;'
                f'background:#F8FAFC;border:1px solid {core.LINE};color:{core.NAVY};'
                f'font-size:.82rem;font-weight:600">{escape(msg.split(" (")[0])}</span>'
            )
            offer_block = core.badge(escape(core.OFFER[t]), core.RED) if core.OFFER[t] else ""
            rows += (
                f'<tr>'
                f'<td style="white-space:nowrap"><b>{escape(name)}</b>'
                f'<div style="color:{core.GRAY};font-size:.75rem">{escape(core.label(c))} {escape(core.fmt(c, row.at[msno, c]))}</div></td>'
                f'<td style="white-space:nowrap"><span style="display:inline-block;padding:.14rem .5rem;border-radius:6px;'
                f'background:#EEF2F6;color:{core.NAVY};font-size:.78rem;font-weight:600">{escape(when)}</span></td>'
                f'<td><div style="display:flex;flex-wrap:wrap;align-items:center;gap:.35rem">'
                f'{ch_badge}{msg_block}{offer_block}</div></td>'
                f'</tr>'
            )
            if len(seen) == 3:
                break

        if t == "저위험":
            st.markdown(core.alert("ok", "별도 개입 불필요", "일반 추천만 유지 · 불필요한 알림 피로 방지"), unsafe_allow_html=True)
        elif rows:
            st.markdown(
                f'<table class="tbl">'
                f'<tr><th style="width:24%">이탈 원인</th><th style="width:15%">권장 시점</th>'
                f'<th>채널 · 메시지 방향 · 등급 혜택</th></tr>'
                f'{rows}</table>',
                unsafe_allow_html=True,
            )
            st.markdown('<div style="height:.65rem"></div>', unsafe_allow_html=True)
            if st.button("이 회원 리텐션 캠페인 실행", type="primary", icon=":material/bolt:", width="stretch"):
                st.session_state["picked"] = [msno]
                st.switch_page(st.session_state["pages"]["리텐션 액션"])
        else:
            st.caption("위험을 높이는 특이 요인이 없습니다.")