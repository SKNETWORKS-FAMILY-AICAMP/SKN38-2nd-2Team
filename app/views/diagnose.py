"""회원 위험 진단: 전체 회원 중 1명의 이탈 확률 · 저위험 회원 비교 · SHAP 이유 · 대책 · 만료 전 4주 기록
상단 바 = 회원 선택 + 주요 변수 값 바꿔 보기 (what-if, 바꾸면 즉시 재계산)
진입: 사이드바 메뉴 / 위험 회원 목록의 [진단 보기] / URL ?msno=회원ID
"""
import numpy as np
import pandas as pd
import streamlit as st
from app import core

D = core.get()
X, probabilities, TIER = core.prediction_population(D["data"], D["name"])

# ── 회원 후보: 넘겨받은 회원 + 목록에서 고른 회원 + 위험도별(고·중·저) 확률 순으로 고르게 100명씩 ──
pool = []
for t_ in ["고위험", "중위험", "저위험"]:
    s_ = probabilities[TIER == t_].sort_values(ascending=False)
    pool += s_.index[np.linspace(0, len(s_) - 1, min(100, len(s_))).astype(int)].tolist()
risky = probabilities[TIER != "저위험"]
qp = st.query_params.get("msno")
if qp in probabilities.index and qp != st.session_state.get("msno"):
    st.session_state["msno"] = qp
current = st.session_state.get("msno")
default_pool = risky if not risky.empty else probabilities
cur = current if current in probabilities.index else (default_pool - 0.85).abs().idxmin()
opts = list(dict.fromkeys([cur] + [m for m in st.session_state.get("picked", []) if m in probabilities.index] + pool))
# 바꿔 볼 변수: 역할별(공백·14일 청취·해지·요금제·자동갱신) 이 데이터의 열
EDIT = [c for c in (core.col(X, *core.ROLE[k]) for k in ("gap", "listen14", "cancel", "plan", "auto")) if c]
q = D["X_tr"][EDIT].quantile([0, .99])

# ── 머리말 (제목은 예측 후 채움) ──
core.top("회원 상세 진단", "🎯 단일 회원 진단")
title_slot = st.empty()

# ── 상단 바: 회원 선택 + what-if ──
with core.controls("diag", "⚙️ 회원 선택 · 값 바꿔 보기 (바꾸면 바로 다시 예측)"):
    BOOL = [c for c in EDIT if core.LABEL.get(c, (c, "n"))[1] == "b"]
    NUM = [c for c in EDIT if c not in BOOL]
    # 1줄: 회원 · 켬/끔 변수 · 원래 값 / 2줄: 숫자 변수 슬라이더
    top = st.columns([2.4] + [1] * len(BOOL) + [2.2 - len(BOOL) * .9, .8], vertical_alignment="bottom")
    msno = top[0].selectbox("회원 (이탈 확률)", opts, index=opts.index(cur),
                            format_func=lambda m: f"{core.short(m)}  ·  {probabilities[m]:.0%}  ·  {TIER[m]}")
    st.session_state["msno"] = msno
    st.query_params["msno"] = msno
    nonce = st.session_state.get("nonce", 0)
    row = X.loc[[msno]].copy()
    for c, col in zip(BOOL, top[1:]):
        v = row.at[msno, c]
        miss = pd.isna(v)  # 기록 없음 → 선택 없이 두고 결측 그대로 예측
        pick = col.segmented_control(core.label(c) + (" (기록 없음)" if miss else ""), ["켬", "끔"],
                                     default=None if miss else ("켬" if v >= .5 else "끔"), key=f"{c}_{msno}_{nonce}")
        if pick:
            row.at[msno, c] = float(pick == "켬")
    if top[-1].button("↺ 원래 값", width="stretch"):
        st.session_state["nonce"] = nonce + 1
        st.rerun()
    for c, col in zip(NUM, st.columns(max(len(NUM), 1), gap="large")):
        v, kind = row.at[msno, c], core.LABEL.get(c, (c, "n"))[1]
        k = 3600 if kind == "h" else 1  # 초 → 시간
        lo, hi = float(q.at[0, c]), float(max(q.at[.99, c], v if pd.notna(v) else 0))
        hi = hi if hi > lo else lo + 1
        miss = pd.isna(v)  # 기록 없음 → 슬라이더를 움직이기 전까지 결측 그대로 예측 (0으로 채우지 않음)
        val = col.slider(core.label(c) + (" (시간)" if k > 1 else "") + (" · 기록 없음" if miss else ""), lo / k, hi / k,
                         float((lo if miss else v) / k), format="%.1f" if k > 1 else "%.2f" if kind == "p" else "%.0f",
                         key=f"{c}_{msno}_{nonce}")
        if not (miss and val == lo / k):
            row.at[msno, c] = val * k

# ── 예측 · 기여도 ──
p, p0 = float(core.predict_rows(D, row)[0]), float(probabilities[msno])
t = str(core.tier(D, np.array([p]))[0])
S = core.contrib(D, row).iloc[0].sort_values(key=abs, ascending=False)
changed = abs(p - p0) > 1e-9
avg = probabilities.mean()
title_slot.markdown(f'<div class="h1">회원 {core.short(msno)} 이탈 위험 진단 · {t} {p:.0%}</div><div class="sub">'
                    f'만료 직전 이용 기록 · 저위험 회원 대비 차이 · 이탈 위험 요인(SHAP) · 추천 대책 (전체 평균 이탈 예측 확률 {avg:.1%})</div>',
                    unsafe_allow_html=True)
core.gap()

c1, c2, c3 = st.columns([1, 1.1, 1.2])
# ── 이탈 확률 ──
with c1, core.card("prob"):
    core.title("이탈 확률", f"원래 {p0:.0%} → 변경 후" if changed else "")
    rank = max((probabilities >= p).mean(), .001)  # 이 회원 이상 위험한 전체 회원 중 비율
    BASIS = {"고위험": f"고위험 기준 {D['high']:.2f} 이상", "중위험": f"대응 기준 {D['mid']:.2f} 이상",
             "저위험": f"대응 기준 {D['mid']:.2f} 미만"}
    delta = (f'<div style="margin-top:.5rem;font-weight:700;color:{core.ink(core.RED if p > p0 else core.GREEN)}">'
             f'{"▲" if p > p0 else "▼"} {abs(p - p0) * 100:.1f}%p</div>' if changed else "")
    st.markdown(f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:1.2rem;margin-top:.8rem">{core.donut(p, core.tier_color(t))}'
                f'<div>{core.badge(t, core.tier_color(t))}<div style="color:#4A5A6A;font-size:.88rem;margin-top:.5rem;line-height:1.75">'
                f'구독 유지 확률 <b>{1 - p:.0%}</b><br>{BASIS[t]}<br>위험 순위: 100명 중 {int(np.ceil(rank * 100))}번째</div>'
                f'{delta}</div></div>',
                unsafe_allow_html=True)

# ── 저위험 회원 평균과 비교 (영향 큰 변수 4개) ──
with c2, core.card("cmp"):
    core.title("저위험 회원 평균 대비", "영향 큰 변수 4개")
    keep = X.loc[TIER.eq("저위험")]
    html = ""
    for c in [c for c in S.index if c in row][:4]:
        v, m, hi = row.at[msno, c], keep[c].mean(), max(D["X_tr"][c].quantile(.99), 1e-9)
        html += core.bar(f"{core.label(c)} <b>{core.fmt(c, v)}</b>", f"저위험 평균 {core.fmt(c, m)}",
                         (v if pd.notna(v) else 0) / hi, core.RED if S[c] > 0 else core.CYAN, m / hi)
    st.markdown(html + f'<div style="color:{core.GRAY};font-size:.78rem;margin-top:.8rem">막대 = 이 회원 (빨강 = 위험↑ 요인) · '
                f'세로선 = 저위험 회원 평균</div>', unsafe_allow_html=True)

# ── 추천 대책 (위험을 올린 원인 묶음별 1개, 최대 3개) ──
with c3, core.card("act"):
    core.title("추천 대책", "위험도 × 요인 × 비용")
    seen, html = set(), ""
    for c in S[S > 0].index:
        k = core.CAUSE.get(c, "etc")
        if k in seen:
            continue
        seen.add(k)
        name, act, when, ch, cost = core.ACTION[k]
        html += (f'<div style="display:flex;gap:1rem;padding:.6rem 0;border-bottom:1px solid #EEF2F5">'
                 f'<div style="color:{core.INK};font-weight:800;min-width:72px">{when}</div>'
                 f'<div><b style="font-weight:600">{act}</b> · {ch}<div style="color:{core.GRAY};font-size:.8rem">'
                 f'원인: {core.label(c)} ({name}) · 비용 {cost}</div></div></div>')
        if len(seen) == 3:
            break
    if t == "저위험":  # 리텐션 전략과 같은 기준: 저위험은 비용 쓰지 않음
        html = (f'<div class="note" style="margin-top:.2rem">기준선 {D["mid"]:.2f} 미만 → <b>별도 대응 없음</b> (비용 절약)<br>'
                '일반 추천만 유지 · 불필요한 알림으로 인한 피로 방지</div>'
                + (f'<div style="color:{core.GRAY};font-size:.82rem;margin-top:.7rem">위험이 올라가면 쓸 대책 (참고)</div>'
                   + html.replace(core.CYAN, core.GRAY) if html else ""))
    st.markdown(html or "위험을 올린 요인이 없습니다.", unsafe_allow_html=True)

c4, c5 = st.columns([1.15, 1])
# ── 왜 위험한가: SHAP ──
with c4, core.card("why"):
    core.title("이탈 위험 요인", "이탈 확률을 올린(빨강)·내린(파랑) 요인 · SHAP, 확률 %p")
    st.markdown(core.shap_bars(S, row.loc[msno]), unsafe_allow_html=True)

# ── 만료 전 4주 이용 기록 (주별 열이 있을 때) ──
with c5, core.card("hist"):
    core.title("만료 전 4주 이용 기록")
    need = ["secs_7d", "secs_14d", "secs_prev", "days_7d", "days_14d", "days_prev", "n100_7d", "nall_7d",
            "n100_14d", "nall_14d", "n100_prev", "nall_prev"]
    if all(c in X for c in need):
        r = X.loc[msno]
        div = lambda a, b: a / b if b else np.nan
        weeks = [("3~4주 전<br><small>(주평균)</small>", (r.secs_prev / 2, r.days_prev / 2, div(r.n100_prev, r.nall_prev))),
                 ("2주 전", (r.secs_14d - r.secs_7d, r.days_14d - r.days_7d, div(r.n100_14d - r.n100_7d, r.nall_14d - r.nall_7d))),
                 ("1주 전", (r.secs_7d, r.days_7d, div(r.n100_7d, r.nall_7d)))]
        rows = [("청취 시간", lambda x: f"{x / 3600:.1f}h", 0), ("청취 일수", lambda x: f"{x:.0f}일", 1),
                ("끝까지 들은 비율", lambda x: "-" if pd.isna(x) else f"{x:.0%}", 2)]
        head = "".join(f'<th style="color:{core.GRAY};font-weight:500;padding:.4rem;text-align:center;border:none">{w}</th>'
                       for w, _ in weeks)
        body = ""
        for name, f, i in rows:
            vals = [w[i] for _, w in weeks]
            mx = np.nanmax(vals) if np.any(pd.notna(vals)) and np.nanmax(vals) > 0 else 1
            cells = "".join(f'<td style="padding:.5rem;text-align:center;border:none"><span class="pill" style="background:rgba(15,181,232,'
                            f'{0.15 + 0.6 * (0 if pd.isna(v) else v / mx):.2f})">{f(v)}</span></td>' for v in vals)
            body += f'<tr style="border-top:1px solid #EEF2F5"><td style="padding:.5rem;font-size:.9rem;border:none">{name}</td>{cells}</tr>'
        st.markdown(f'<table style="width:100%;border-collapse:collapse;border:none"><tr><th style="border:none"></th>{head}</tr>'
                    f'{body}</table>', unsafe_allow_html=True)
        old, new = weeks[0][1][0], weeks[2][1][0]
        msg = ("만료 직전 청취가 이전 대비 절반 이하로 급감한 패턴" if old > 0 and new < old * .5 else
               "만료 직전 청취가 늘어난 패턴" if new > old * 1.2 else "만료 전 청취량이 비슷하게 유지된 패턴")
        st.markdown(f'<div class="note">ℹ️ {msg}</div>', unsafe_allow_html=True)
    elif all(c in X for c in ("secs_7d_sum", "secs_14d_sum", "secs_30d_sum")):  # 7·14·30일 누적 청취만 있는 데이터
        r = X.loc[msno]
        prev = (r.secs_14d_sum - r.secs_trend_14d) if "secs_trend_14d" in X else (r.secs_30d_sum - r.secs_14d_sum) / 16 * 14  # 직전 14일 합
        wk = [("3~4주 전<br><small>(주평균)</small>", prev / 2),
              ("2주 전", r.secs_14d_sum - r.secs_7d_sum), ("1주 전", r.secs_7d_sum)]
        mx = max(max(v for _, v in wk), 1)
        head = "".join(f'<th style="color:{core.GRAY};font-weight:500;padding:.4rem;text-align:center;border:none">{w}</th>' for w, _ in wk)
        cells = "".join(f'<td style="padding:.5rem;text-align:center;border:none"><span class="pill" style="background:rgba(15,181,232,'
                        f'{0.15 + 0.6 * max(v, 0) / mx:.2f})">{v / 3600:.1f}h</span></td>' for _, v in wk)
        st.markdown(f'<table style="width:100%;border-collapse:collapse;border:none"><tr><th style="border:none"></th>{head}</tr>'
                    f'<tr style="border-top:1px solid #EEF2F5"><td style="padding:.5rem;font-size:.9rem;border:none">청취 시간</td>{cells}</tr>'
                    '</table>', unsafe_allow_html=True)
        old, new = wk[0][1], wk[2][1]
        msg = ("만료 직전 청취가 이전 대비 절반 이하로 급감한 패턴" if old > 0 and new < old * .5 else
               "만료 직전 청취가 늘어난 패턴" if new > old * 1.2 else "만료 전 청취량이 비슷하게 유지된 패턴")
        st.markdown(f'<div class="note">ℹ️ {msg}<br><small>이 데이터는 7·14·30일 누적 청취만 있어 주별 값을 차이로 계산 '
                    '(3~4주 전 = 14~27일 전 합 ÷ 2)</small></div>', unsafe_allow_html=True)
    else:
        st.info("이 데이터에는 주별 청취 열(secs_7d·secs_14d·secs_prev 등)이 없습니다.")
