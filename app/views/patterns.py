"""02 이탈 원인 및 패턴 분석 — 위험 등급(다중 선택+전체) 및 세그먼트 교차 분석."""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
from app import core

st.markdown(
    "<style>[data-testid='stColumn'] { min-width: 0 !important; }</style>",
    unsafe_allow_html=True,
)

D = core.get()
all_features, probabilities, tiers = core.prediction_population(D["data"], D["name"])
auto, plan, gap, cancel, full = (
    core.col(all_features, *core.ROLE[k]) for k in ("auto", "plan", "gap", "cancel", "full")
)
listen7 = core.col(all_features, "secs_7d_sum", "secs_7d")
listen30 = core.col(all_features, "secs_30d_sum", "secs_all")
tenure = core.col(all_features, "tenure_days", "reg_days")

POSITIVE_HOURS = np.nextafter(0.0, 1.0)
RISK_BINS = {
    "0시간 (미청취)", "0일 (미접속)", "1~3일",
    "15~29일", "30일 이상", "30일권", "30일 미만",
}
TIER_BUTTONS = ["고위험", "중위험", "저위험", "전체"]
BASE_TIERS = ["고위험", "중위험", "저위험"]

BASE_BAR_COLOR = "#94A3B8"
NORMAL_DIST_COLOR = "#475569"


def _sync_tier_selection():
    """'전체' 클릭 시 3개 등급이 한 번에 선택되도록 상태 동기화."""
    cur = st.session_state.get("patterns_tier_multi") or []
    prev = st.session_state.get("_prev_patterns_tiers", ["고위험", "중위험"])
    if "전체" in cur and "전체" not in prev:
        st.session_state["patterns_tier_multi"] = BASE_TIERS.copy()
    elif "전체" in cur:
        st.session_state["patterns_tier_multi"] = [t for t in cur if t != "전체"] or BASE_TIERS.copy()
    elif not cur:
        st.session_state["patterns_tier_multi"] = BASE_TIERS.copy()
    st.session_state["_prev_patterns_tiers"] = list(st.session_state["patterns_tier_multi"])


def filter_population(features, risk_tiers, active_tiers, is_all_tiers, auto_opt, tenure_opt, plan_opt):
    """위험 등급 + 자동갱신 상태 + 가입 기간 + 요금제 주기 교차 필터."""
    base_mask = pd.Series(True, index=features.index)

    if auto and auto_opt != "전체":
        base_mask &= features[auto].lt(.5) if auto_opt == "자동갱신 OFF" else features[auto].ge(.5)

    if tenure and tenure_opt != "전체":
        if tenure_opt == "1년 미만 (신규)":
            base_mask &= features[tenure].lt(365)
        elif tenure_opt == "1~3년 (중기)":
            base_mask &= features[tenure].between(365, 1094)
        elif tenure_opt == "3년 이상 (장기)":
            base_mask &= features[tenure].ge(1095)

    if plan and plan_opt != "전체":
        if plan_opt == "30일 이하 단기":
            base_mask &= features[plan].between(1, 31)
        elif plan_opt == "90일 이상 장기":
            base_mask &= features[plan].ge(90)

    sub_features = features.loc[base_mask]
    sub_tiers = risk_tiers.loc[base_mask]
    target_mask = sub_features.index.isin(sub_tiers.index[sub_tiers.isin(active_tiers)])

    if is_all_tiers or "저위험" in active_tiers:
        baseline_mask = sub_tiers.ne("저위험")
        baseline_label = "고·중위험"
    else:
        baseline_mask = sub_tiers.eq("저위험")
        baseline_label = "저위험 회원"

    return sub_features.loc[target_mask], sub_features.loc[baseline_mask], baseline_label


def render_uniform_distribution(counts, summary_line):
    """통일된 가로 분포 차트 + 두괄식 핵심 요약."""
    total = max(int(counts.sum()), 1)
    max_cnt = max(int(counts.max()), 1)
    rows = []
    for label, cnt in counts.items():
        cnt = int(cnt)
        share = cnt / total
        width_pct = max(cnt / max_cnt * 100, 1.5) if cnt > 0 else 0
        is_risk = str(label) in RISK_BINS
        bar_color = core.RED if is_risk else NORMAL_DIST_COLOR
        txt_color = core.ink(core.RED) if is_risk else core.NAVY
        badge = '<span class="dist-tag">위험</span>' if is_risk else ""
        rows.append(
            f'<div class="udist-row">'
            f'  <div class="udist-lbl">{escape(str(label))}{badge}</div>'
            f'  <div class="udist-track"><div class="udist-fill" style="width:{width_pct:.1f}%;background:{bar_color}"></div></div>'
            f'  <div class="udist-pct" style="color:{txt_color}">{share:.1%}</div>'
            f'  <div class="udist-cnt">{cnt:,}명</div>'
            f'</div>'
        )

    st.html(
        f"""<style>
        .udist-wrap {{display:flex; flex-direction:column; margin-top:.15rem}}
        .udist-row {{display:grid; grid-template-columns:8.8rem 1fr 3.6rem 4.6rem; align-items:center; gap:.65rem;
                     padding:.5rem .2rem; border-bottom:1px solid #F1F5F9}}
        .udist-row:last-child {{border-bottom:none}}
        .udist-lbl {{font-size:.84rem; font-weight:600; color:{core.NAVY}; display:flex; align-items:center; gap:.35rem; white-space:nowrap}}
        .dist-tag {{font-size:.66rem; font-weight:700; color:{core.ink(core.RED)}; background:#FDE3E8; padding:1px 5px; border-radius:4px}}
        .udist-track {{height:8px; background:#EEF2F6; border-radius:999px; overflow:hidden}}
        .udist-fill {{height:100%; border-radius:999px}}
        .udist-pct {{font-size:.85rem; font-weight:800; text-align:right; font-variant-numeric:tabular-nums}}
        .udist-cnt {{font-size:.78rem; color:{core.GRAY}; text-align:right; font-variant-numeric:tabular-nums}}
        .udist-note {{margin-top:.8rem; padding:.6rem .8rem; border-radius:8px; background:{core.SOFT[core.CYAN]};
                      border-left:3.5px solid {core.CYAN}; font-size:.82rem; font-weight:600; color:{core.NAVY}; line-height:1.45}}
        </style>
        <div class="udist-wrap">{"".join(rows)}</div>
        <div class="udist-note">{escape(summary_line)}</div>"""
    )


def render_cohort_comparison(selected_X, baseline_X, selected_label, baseline_label, cohort_color, is_risk_selected=True):
    """선택 그룹 vs 비교 기준 그룹 핵심 행동 격차 비교."""
    metrics = []
    if auto:
        s_val, b_val = selected_X[auto].lt(.5).mean(), baseline_X[auto].lt(.5).mean()
        diff = (s_val - b_val) * 100
        metrics.append(("자동갱신 OFF 비율 · 결제 이탈 직결", s_val, b_val, f"{s_val:.1%}", f"{b_val:.1%}", f"{diff:+.1f}%p", max(s_val, b_val, .01), diff > 0))
    if listen7:
        s_val, b_val = selected_X[listen7].le(0).mean(), baseline_X[listen7].le(0).mean()
        diff = (s_val - b_val) * 100
        metrics.append(("최근 7일 무청취 비율 · WAU 활동 단절", s_val, b_val, f"{s_val:.1%}", f"{b_val:.1%}", f"{diff:+.1f}%p", max(s_val, b_val, .01), diff > 0))
    if listen30:
        s_val, b_val = float((selected_X[listen30] / 3600).mean()), float((baseline_X[listen30] / 3600).mean())
        diff = s_val - b_val
        metrics.append(("최근 30일 청취 시간 · 구독 활용도", s_val, b_val, f"{s_val:.1f}시간", f"{b_val:.1f}시간", f"{diff:+.1f}시간", max(s_val, b_val, 1.0), diff < 0))
    if "ratio_25" in selected_X:
        s_val, b_val = float(selected_X["ratio_25"].mean()), float(baseline_X["ratio_25"].mean())
        diff = (s_val - b_val) * 100
        metrics.append(("25% 미만 조기 스킵률 · 콘텐츠 불만족", s_val, b_val, f"{s_val:.1%}", f"{b_val:.1%}", f"{diff:+.1f}%p", max(s_val, b_val, .01), diff > 0))
    elif full:
        s_val, b_val = float(selected_X[full].mean()), float(baseline_X[full].mean())
        diff = (s_val - b_val) * 100
        metrics.append(("곡 완청 비율 · 청취 몰입도", s_val, b_val, f"{s_val:.1%}", f"{b_val:.1%}", f"{diff:+.1f}%p", max(s_val, b_val, .01), diff < 0))
    if cancel:
        s_val, b_val = selected_X[cancel].gt(0).mean(), baseline_X[cancel].gt(0).mean()
        diff = (s_val - b_val) * 100
        metrics.append(("과거 해지 이력 비율 · 반복 이탈 성향", s_val, b_val, f"{s_val:.1%}", f"{b_val:.1%}", f"{diff:+.1f}%p", max(s_val, b_val, .01), diff > 0))

    if not metrics:
        st.info("비교할 행동 지표가 없습니다.")
        return

    s_color = cohort_color
    b_color = BASE_BAR_COLOR if is_risk_selected else core.RED

    rows_html = []
    for title, s_v, b_v, s_txt, b_txt, diff_txt, scale, is_worse in metrics:
        s_w = min(max(s_v / scale * 100, 2), 100)
        b_w = min(max(b_v / scale * 100, 2), 100)
        diff_color = core.ink(cohort_color) if is_worse else core.NAVY
        rows_html.append(
            f'<div class="cmp-item">'
            f'  <div class="cmp-head"><b>{escape(title)}</b><span style="color:{diff_color};font-weight:700">{escape(diff_txt)}</span></div>'
            f'  <div class="cmp-row"><span class="cmp-lbl">{escape(selected_label)}</span>'
            f'    <div class="cmp-track"><div class="cmp-fill" style="width:{s_w:.1f}%;background:{s_color}"></div></div>'
            f'    <span class="cmp-val">{escape(s_txt)}</span></div>'
            f'  <div class="cmp-row"><span class="cmp-lbl">{escape(baseline_label)}</span>'
            f'    <div class="cmp-track"><div class="cmp-fill" style="width:{b_w:.1f}%;background:{b_color}"></div></div>'
            f'    <span class="cmp-val">{escape(b_txt)}</span></div>'
            f'</div>'
        )

    st.html(
        f"""<style>
        .cmp-legend {{display:flex; gap:1rem; font-size:.8rem; color:{core.GRAY}; margin-bottom:.6rem}}
        .cmp-legend span {{display:inline-flex; align-items:center; gap:.35rem}}
        .cmp-legend i {{width:10px; height:10px; border-radius:3px; display:inline-block}}
        .cmp-item {{margin-bottom:.7rem; padding-bottom:.6rem; border-bottom:1px solid #F1F5F9}}
        .cmp-item:last-child {{margin-bottom:0; padding-bottom:0; border-bottom:none}}
        .cmp-head {{display:flex; justify-content:space-between; font-size:.84rem; color:{core.NAVY}; margin-bottom:.25rem}}
        .cmp-row {{display:grid; grid-template-columns:5.4rem 1fr 4.2rem; align-items:center; gap:.5rem; margin:.16rem 0}}
        .cmp-lbl {{font-size:.76rem; color:{core.GRAY}; white-space:nowrap}}
        .cmp-track {{height:7px; background:#EEF2F6; border-radius:999px; overflow:hidden}}
        .cmp-fill {{height:100%; border-radius:999px}}
        .cmp-val {{font-size:.8rem; font-weight:700; color:{core.NAVY}; text-align:right; font-variant-numeric:tabular-nums}}
        </style>
        <div class="cmp-legend">
          <span><i style="background:{s_color}"></i>{escape(selected_label)} ({len(selected_X):,}명)</span>
          <span><i style="background:{b_color}"></i>{escape(baseline_label)} ({len(baseline_X):,}명)</span>
        </div>
        {"".join(rows_html)}"""
    )


def render_condition_table(features, scores):
    conditions = [
        ("자동갱신 OFF · 만료 시 즉시 이탈", core.ROLE["auto"], lambda s: s.lt(.5)),
        ("최근 7일 무청취 · 주간 활성(WAU) 단절", ("secs_7d_sum", "secs_7d"), lambda s: s.le(0)),
        ("단기 요금제 31일 이하 · 매월 갱신 이탈 노출", core.ROLE["plan"], lambda s: s.between(1, 31)),
        ("마지막 청취 후 8일 이상 경과 · 휴면 전환", core.ROLE["gap"], lambda s: s.ge(8)),
        ("과거 해지 기록 보유 · 반복 이탈 성향", core.ROLE["cancel"], lambda s: s.gt(0)),
    ]
    tr_html = []
    td_pad = "padding:10px 12px; vertical-align:middle; font-size:0.85rem; white-space:nowrap;"
    for cond_label, columns, matches in conditions:
        column = core.col(features, *columns)
        if column is None:
            continue
        result = scores.loc[matches(features[column])]
        cnt_txt = f"{len(result):,}명"
        prob_txt = f"{result.mean():.1%}" if len(result) else "—"
        exp_txt = f"{result.sum():,.0f}명" if len(result) else "0명"
        tr_html.append(
            f'<tr style="border-bottom:1px solid #F1F5F9;">'
            f'<td style="{td_pad} text-align:left; font-weight:600; color:{core.NAVY};">{escape(cond_label)}</td>'
            f'<td style="{td_pad} text-align:right; color:#1E293B;">{cnt_txt}</td>'
            f'<td style="{td_pad} text-align:right; font-weight:700; color:{core.ink(core.RED)};">{prob_txt}</td>'
            f'<td style="{td_pad} text-align:right; font-weight:700; color:{core.NAVY};">{exp_txt}</td>'
            f'</tr>'
        )
    if not tr_html:
        st.info("비교 조건 데이터가 없습니다.")
        return

    th_style = "padding:8px 12px 10px 12px; border-bottom:1.5px solid #E2E8F0; color:#475569; font-weight:700; font-size:0.8rem; white-space:nowrap;"
    st.markdown(
        '<div style="width:100%; overflow-x:auto;">'
        '<table style="width:100%; border-collapse:collapse; margin-top:4px;">'
        '<thead><tr>'
        f'<th style="{th_style} text-align:left;">이탈 위험 조건</th>'
        f'<th style="{th_style} text-align:right;">해당 회원</th>'
        f'<th style="{th_style} text-align:right;">평균 이탈 예측 확률</th>'
        f'<th style="{th_style} text-align:right;">예상 이탈 인원</th>'
        '</tr></thead>'
        f'<tbody>{"".join(tr_html)}</tbody>'
        '</table>'
        '</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 헤더 & 1단: 위험 등급(중복 선택 + 전체) · 자동갱신 상태 · 가입 기간 · 요금제 주기
# ══════════════════════════════════════════════════════════════════════════════
core.header(
    "이탈 패턴 분석",
    "이탈 원인 및 패턴 분석",
    f"예측 대상 {len(all_features):,}명 · 위험 등급 및 세그먼트별 핵심 행동 격차 분석",
)

# ── 헤더 ──
title_slot = st.empty()

# ── 1단: 회원 선택 & What-If 시뮬레이션 ──
with core.controls("pat", "분석 세그먼트 설정"):
    f1, f2, f3, f4 = st.columns([1.65, 1.0, 1.0, 1.0])
    with f1:
        raw_tiers = st.segmented_control(
            "위험 등급 (중복 선택)",
            TIER_BUTTONS,
            selection_mode="multi",
            default=["고위험", "중위험"],
            key="patterns_tier_multi",
            on_change=_sync_tier_selection,
            width="stretch",
        )
    with f2:
        auto_sel = st.selectbox(
            "자동갱신 상태",
            ["전체", "자동갱신 OFF", "자동갱신 ON"],
            key="patterns_auto_filter",
            help="자동갱신 ON이면서 위험군인 회원은 결제 해지 전 단계의 잠재 이탈군입니다.",
        )
    with f3:
        tenure_sel = st.selectbox("가입 기간", ["전체", "1년 미만 (신규)", "1~3년 (중기)", "3년 이상 (장기)"], key="patterns_tenure_filter")
    with f4:
        plan_sel = st.selectbox("요금제 주기", ["전체", "30일 이하 단기", "90일 이상 장기"], key="patterns_plan_filter")

active_tiers = [t for t in BASE_TIERS if t in (raw_tiers or BASE_TIERS)] or BASE_TIERS
is_all_tiers = set(active_tiers) == set(BASE_TIERS)
who_label = "전체 회원" if is_all_tiers else "·".join(active_tiers)

X, X_base, baseline_label = filter_population(all_features, tiers, active_tiers, is_all_tiers, auto_sel, tenure_sel, plan_sel)
selected_count = len(X)
segment_total = len(all_features) if is_all_tiers else (selected_count + len(X_base))
is_risk_selected = (not is_all_tiers) and ("저위험" not in active_tiers)

if is_all_tiers:
    cohort_color = core.NAVY
elif active_tiers == ["중위험"]:
    cohort_color = core.AMBER
elif active_tiers == ["저위험"]:
    cohort_color = core.GRAY
else:
    cohort_color = core.RED

plan_order = ["30일 미만", "30일권", "31~89일", "90일+"]
plan_groups = (
    pd.cut(X[plan], [0, 30, 31, 90, np.inf], labels=plan_order, right=False).astype(object)
    if plan and selected_count else pd.Series(dtype=object)
)

core.gap()
k = st.columns(4)
with k[0]:
    sub = f"세그먼트 내 {selected_count / max(segment_total, 1):.1%}"
    if auto and selected_count:
        sub += f" · 갱신 OFF {X[auto].lt(.5).mean():.1%}"
    core.kpi("분석 대상 규모", f"{selected_count:,}명", sub, cohort_color)
with k[1]:
    if listen7 and selected_count:
        no7_cnt = int(X[listen7].le(0).sum())
        core.kpi("최근 7일 무청취율", f"{no7_cnt / selected_count:.1%}", f"{no7_cnt:,}명 · 주간 활성(WAU) 단절", core.NAVY)
    else:
        core.kpi("최근 7일 무청취율", "—", "데이터 없음", core.NAVY)
with k[2]:
    if gap and selected_count:
        gap_days = X[gap].where(X[gap].ge(0), 0)
        if "total_day" in X:
            gap_days = gap_days.where(X["total_day"].gt(0), 0)
        base_gap = f"{baseline_label} {X_base[gap].where(X_base[gap].ge(0), 0).mean():.1f}일" if len(X_base) else "비교군 없음"
        core.kpi("평균 청취 공백", f"{gap_days.mean():.1f}일", f"마지막 청취 경과 · {base_gap}", core.NAVY)
    else:
        core.kpi("평균 청취 공백", "—", "데이터 없음", core.NAVY)
with k[3]:
    if plan and selected_count:
        core.kpi(
            "30일 요금제 비중",
            f"{plan_groups.eq('30일권').mean():.1%}",
            f"장기권(90일+) {plan_groups.eq('90일+').mean():.1%}",
            core.NAVY,
        )
    else:
        core.kpi("30일 요금제 비중", "—", "데이터 없음", core.NAVY)

core.gap()
# ── 2단: 좌측(행동 격차 비교) + 우측(구간별 세부 분포) ──
col_left, col_right = st.columns(2)

with col_left, core.card("cohort_cmp"):
    core.title(
        f"{who_label} vs {baseline_label} 행동 격차",
        f"{who_label}({selected_count:,}명) vs {baseline_label}({len(X_base):,}명) · 주요 지표 차이",
    )
    if X.empty or X_base.empty:
        st.info("선택한 세그먼트에 비교할 회원 표본이 부족합니다.")
    else:
        render_cohort_comparison(X, X_base, who_label, baseline_label, cohort_color, is_risk_selected=is_risk_selected)

with col_right, core.card("dist_tabs"):
    core.title("행동·이용 패턴 세부 분포", f"대상 {selected_count:,}명 기준 구간 비중 · 붉은 표시는 위험 구간")
    dist_tabs = ["최근 7일 청취", "청취 경과일", "요금제 기간", "30일 청취 시간"]
    chosen_tab = st.segmented_control(
        "분포 항목",
        dist_tabs,
        default="최근 7일 청취",
        key="patterns_dist_tab",
        label_visibility="collapsed",
        width="stretch",
    ) or "최근 7일 청취"

    if X.empty:
        st.info("선택한 조건에 해당하는 회원이 없습니다.")
    elif chosen_tab == "최근 7일 청취" and listen7:
        labels_7d = ["0시간 (미청취)", "1시간 미만", "1~3시간", "3~5시간", "5~10시간", "10시간+"]
        s_7d = pd.cut(
            X[listen7] / 3600,
            [0, POSITIVE_HOURS, 1, 3, 5, 10, np.inf],
            labels=labels_7d,
            right=False,
        )
        counts = s_7d.value_counts().reindex(labels_7d, fill_value=0)
        zero_cnt = int(counts["0시간 (미청취)"])
        render_uniform_distribution(
            counts,
            f"핵심 요약: 최근 7일 미청취 {zero_cnt:,}명({zero_cnt / max(selected_count, 1):.1%}) — 만료 전 즉각 푸시 개입 최우선 타깃",
        )
    elif chosen_tab == "청취 경과일" and gap:
        gap_order = ["0~3일", "4~7일", "8~14일", "15~29일", "30일 이상"]
        g_series = pd.cut(X[gap], [0, 4, 8, 15, 30, np.inf], labels=gap_order, right=False).astype(object)
        if "total_day" in X:
            g_series = g_series.mask(X["total_day"].eq(0), "청취 기록 없음")
            gap_order = [*gap_order, "청취 기록 없음"]
        counts = g_series.fillna("확인 불가").value_counts().reindex(gap_order, fill_value=0)
        counts = counts.loc[counts.gt(0)]
        long_gap = int(counts.reindex(["15~29일", "30일 이상"], fill_value=0).sum())
        render_uniform_distribution(
            counts,
            f"핵심 요약: 마지막 청취 후 15일 이상 경과 {long_gap:,}명({long_gap / max(selected_count, 1):.1%}) — 장기 휴면 이탈군",
        )
    elif chosen_tab == "요금제 기간" and plan:
        counts = plan_groups.fillna("확인 불가").value_counts().reindex(plan_order, fill_value=0)
        counts = counts.loc[counts.gt(0)]
        short_plan = int(counts.reindex(["30일 미만", "30일권"], fill_value=0).sum())
        render_uniform_distribution(
            counts,
            f"핵심 요약: 30일 이하 단기권 {short_plan:,}명({short_plan / max(selected_count, 1):.1%}) — 매월 갱신 시점 이탈 노출",
        )
    elif chosen_tab == "30일 청취 시간" and listen30:
        labels_30d = ["0시간 (미청취)", "5시간 미만", "5~15시간", "15~30시간", "30시간+"]
        s_30d = pd.cut(
            X[listen30] / 3600,
            [0, POSITIVE_HOURS, 5, 15, 30, np.inf],
            labels=labels_30d,
            right=False,
        )
        counts = s_30d.value_counts().reindex(labels_30d, fill_value=0)
        low_30d = int(counts.reindex(["0시간 (미청취)", "5시간 미만"], fill_value=0).sum())
        render_uniform_distribution(
            counts,
            f"핵심 요약: 최근 30일 총 청취 5시간 미만 {low_30d:,}명({low_30d / max(selected_count, 1):.1%}) — 구독 효용 저하군",
        )
    else:
        st.info("해당 항목을 집계할 컬럼이 없습니다.")

core.gap()
# ── 3단: 조건별 예측 지표 테이블 ──
with core.card("hyp"):
    core.title("조건별 예측 지표", f"대상 {selected_count:,}명 내 세부 위험 조건별 규모 · 예상 이탈 인원 = 조건별 예측 확률 합계(중복 허용)")
    if X.empty:
        st.info("해당 조건에 포함되는 회원이 없습니다.")
    else:
        render_condition_table(X, probabilities.loc[X.index])