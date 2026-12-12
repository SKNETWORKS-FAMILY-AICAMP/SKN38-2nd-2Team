"""회원 위험 진단: test 회원 1명의 이탈 확률 · 유지 회원 비교 · SHAP 요인 · 추천 대책 · 최근 청취 기록 (7·14·30일)
상단 바 = 회원 선택 + 주요 변수 값 바꿔 보기 (what-if, 바꾸면 즉시 재계산)
진입: 사이드바 메뉴 / 위험 회원 목록의 [진단 보기] / URL ?msno=회원ID
"""
import numpy as np
import pandas as pd
import streamlit as st
from app import core

D = core.get()
X_te, p_te = D["X_te"], D["p_te"]

# ── 회원 후보: 넘겨받은 회원 + 목록에서 고른 회원 + 위험도별(고·중·저) 확률 순으로 고르게 100명씩 ──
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
# 바꿔 볼 변수: 역할별(공백·14일 청취·해지·요금제·자동갱신) 이 데이터의 열
EDIT = [c for c in (core.col(X_te, *core.ROLE[k]) for k in ("gap", "listen14", "cancel", "plan", "auto")) if c]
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
                            format_func=lambda m: f"{core.short(m)}  ·  {p_te[m]:.0%}  ·  {TIER[m]}")
    st.session_state["msno"] = msno
    st.query_params["msno"] = msno
    nonce = st.session_state.get("nonce", 0)
    row = X_te.loc[[msno]].copy()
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
p, p0 = float(core.predict_rows(D, row)[0]), float(p_te[msno])
t = str(core.tier(D, np.array([p]))[0])
S = core.contrib(D, row).iloc[0].sort_values(key=abs, ascending=False)
changed = abs(p - p0) > 1e-9
avg = D["y_tr"].mean()
title_slot.markdown(f'<div class="h1">회원 {core.short(msno)} 이탈 위험 진단 · {t} {p:.0%}</div>'
                    f'<div class="sub">전체 평균 이탈률 {avg:.1%}</div>', unsafe_allow_html=True)
core.gap()

c1, c2, c3 = st.columns([1, 1.1, 1.3])
# ── 이탈 확률 ──
with c1, core.card("prob"):
    core.title("이탈 확률", f"원래 {p0:.0%} → 변경 후" if changed else "")
    rank = max((p_te >= p).mean(), .001)  # 이 회원 이상 위험한 test 회원 비율
    delta = (f'<div style="margin-top:.5rem;font-weight:700;color:{core.ink(core.RED if p > p0 else core.GREEN)}">'
             f'{"▲" if p > p0 else "▼"} {abs(p - p0) * 100:.1f}%p</div>' if changed else "")
    st.markdown(f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:1.2rem;margin-top:.8rem">{core.donut(p, core.tier_color(t))}'
                f'<div>{core.badge(t, core.tier_color(t))}<div style="color:#4A5A6A;font-size:.88rem;margin-top:.5rem;line-height:1.75">'
                f'구독 유지 확률 <b>{1 - p:.0%}</b><br>위험 순위 상위 <b>{rank:.1%}</b></div>{delta}</div></div>'
                + core.legend((None, "위험 순위", "test 회원 중 이 회원 이상으로 위험한 회원 비율")), unsafe_allow_html=True)

# ── 유지 회원과 비교: 이 회원 SHAP 상위 4개 변수 ──
keep = D["X_tr"][D["y_tr"] == 0]
top4 = [c for c in S.index if c in row][:4]
with c2, core.card("cmp"):
    core.title("유지 회원과 비교", f"영향 상위 4개 변수 · 전체 영향의 {S[top4].abs().sum() / max(S.abs().sum(), 1e-9):.0%}")
    html = ""
    for c in top4:
        v, m, hi = row.at[msno, c], keep[c].median(), max(D["X_tr"][c].quantile(.99), 1e-9)
        html += core.bar(f"{core.label(c)} <b>{core.fmt(c, v)}</b>", f"유지 회원 {core.fmt(c, m)}",
                         (v if pd.notna(v) else 0) / hi, core.RED if S[c] > 0 else core.CYAN, m / hi)
    st.markdown(html + core.legend((core.RED, "빨강 막대", "이 회원 값 · 이탈 확률을 올린 변수"),
                                   (core.CYAN, "파랑 막대", "이 회원 값 · 이탈 확률을 내린 변수"),
                                   (core.CYAN, "세로선", "유지 회원(학습 데이터 비이탈) 중앙값"),
                                   (None, "선정 기준", "이 회원 |SHAP| 상위 4개 = 확률 변화 설명 비중 순")),
                unsafe_allow_html=True)

# ── 추천 대책: 원인 → 메시지 내용 · 위험도 → 혜택 ──
with c3, core.card("act"):
    core.title("추천 대책", "원인별 메시지 + 위험도별 혜택")
    seen, rows = [], ""
    for c in S[S > 0].index:
        k = core.CAUSE.get(c, "etc")
        if k in seen:
            continue
        seen.append(k)
        name, msg, when, ch = core.ACTION[k]
        rows += (f'<tr><td><b>{name}</b><div style="color:{core.GRAY};font-size:.78rem">{core.label(c)} {core.fmt(c, row.at[msno, c])}</div></td>'
                 f'<td>{msg}</td><td style="white-space:nowrap">{when}</td><td>{core.chan(ch)}<div style="color:{core.GRAY};font-size:.78rem">'
                 f'비용 {core.cost(ch)}</div></td></tr>')
        if len(seen) == 3:
            break
    offer = core.OFFER[t]
    if offer:
        rows += (f'<tr><td><b>혜택</b><div style="color:{core.GRAY};font-size:.78rem">{t}</div></td><td>{offer}</td>'
                 f'<td>메시지와 함께</td><td>{core.chan("쿠폰")}<div style="color:{core.GRAY};font-size:.78rem">사용 시 1개월 요금</div></td></tr>')
    if t == "저위험":
        st.markdown(core.alert("ok", "별도 대응 없음", "일반 추천만 유지 · 불필요한 알림 피로 방지"), unsafe_allow_html=True)
    elif rows:
        st.markdown(f'<table class="tbl"><tr><th>원인</th><th>메시지 내용</th><th>시점</th><th>채널</th></tr>{rows}</table>'
                    + core.legend((None, "원인", "이탈 확률을 올린 변수의 묶음 → 메시지 내용 결정"),
                                  (None, "혜택", "고위험 = 1개월 할인 쿠폰 (기대 회복 가치 > 쿠폰 비용) · 중위험 = 메시지만"),
                                  (None, "시점", "만료 D-n = 만료일 n일 전 발송")), unsafe_allow_html=True)
        if st.button("이 회원 리텐션 캠페인 →", type="primary", width="stretch"):
            st.session_state["picked"] = [msno]
            st.switch_page(st.session_state["pages"]["리텐션 액션"])
    else:
        st.caption("위험을 올린 요인 없음")

c4, c5 = st.columns([1.15, 1])
# ── 이탈 위험 요인: SHAP ──
with c4, core.card("why"):
    core.title("이탈 위험 요인", "SHAP 상위 8개")
    st.markdown(core.shap_bars(S, row.loc[msno])
                + core.legend((core.RED, "빨강 막대", "이탈 확률을 올린 변수"), (core.CYAN, "파랑 막대", "이탈 확률을 내린 변수"),
                              (None, "오른쪽 숫자", "확률 변화 (%p, 모든 변수 합 = 이 회원 확률 − 평균 확률)"),
                              (None, "회색 글자", "이 회원 값")), unsafe_allow_html=True)

# ── 최근 청취 기록: 모델 변수 구간 그대로 (7 · 14 · 30일) ──
with c5, core.card("hist"):
    core.title("최근 청취 기록", "만료일 기준 7 · 14 · 30일")
    W = [w for w in (7, 14, 30) if f"secs_{w}d_sum" in X_te and f"secs_{w}d_mean" in X_te]
    if W:
        r = X_te.loc[msno]
        med = keep[[f"secs_{w}d_sum" for w in W]].median()
        days = lambda w: r[f"secs_{w}d_sum"] / r[f"secs_{w}d_mean"] if r[f"secs_{w}d_mean"] > 0 else 0
        rows = [("청취 시간", [r[f"secs_{w}d_sum"] for w in W], lambda x: f"{x / 3600:.1f}h"),
                ("청취 일수", [days(w) for w in W], lambda x: f"{x:.0f}일"),
                ("청취일 평균", [r[f"secs_{w}d_mean"] for w in W], lambda x: f"{x / 3600:.1f}h"),
                ("유지 회원 청취 시간", list(med.values), lambda x: f"{x / 3600:.1f}h")]
        body = ""
        for name, vals, f in rows:
            mx = max(max(vals), 1e-9)
            cells = "".join(f'<td style="text-align:center"><span class="pill" style="background:rgba(19,159,214,'
                            f'{0.12 + 0.5 * max(v, 0) / mx:.2f})">{f(v)}</span></td>' for v in vals)
            body += f"<tr><td>{name}</td>{cells}</tr>"
        st.markdown('<table class="tbl"><tr><th></th>' + "".join(f'<th style="text-align:center">최근 {w}일</th>' for w in W)
                    + f"</tr>{body}</table>", unsafe_allow_html=True)
        if "secs_trend_14d" in X_te:
            now, prev = r.secs_14d_sum, r.secs_14d_sum - r.secs_trend_14d
            kind, head = (("danger", "청취 급감") if prev > 0 and now < prev * .5 else ("ok", "청취 증가") if now > prev * 1.2
                          else ("info", "청취 유지"))
            st.markdown(core.alert(kind, head, f"최근 14일 {now / 3600:.1f}h · 이전 14일 {prev / 3600:.1f}h"), unsafe_allow_html=True)
        st.markdown(core.legend((None, "청취일 평균", "청취한 날의 하루 평균 (청취 시간 ÷ 청취 일수)"),
                                (None, "유지 회원", "학습 데이터 비이탈 회원 중앙값"),
                                (None, "급감 · 증가", "이전 14일 대비 절반 미만 · 1.2배 초과")), unsafe_allow_html=True)
    else:
        st.info("이 데이터에는 7·14·30일 청취 변수가 없습니다.")
