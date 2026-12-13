"""모델 비교: 보기 = 전체 비교 | 모델별
전체 비교 = 후보(모델별 최고) OOF 성능표 · PR-AUC 막대 · 최종 선택 이유 · 최종 모델 test 혼동행렬 · 모델이 본 이탈 요인(SHAP)
모델별   = 그 모델의 실험(base·tuned…) 표 · 최고 실험의 하이퍼파라미터 · OOF 혼동행렬 (test는 최종 모델만, 팀 규칙)
"""
import json
import altair as alt
import pandas as pd
import streamlit as st
from app import core
from common import config as C

# 좁은 화면(반창)에서도 컬럼/테이블이 옆 카드를 뚫고 나가지 않도록 min-width: 0 및 수직 정렬 고정
st.markdown(
    """
    <style>
    [data-testid="stHorizontalBlock"] { align-items: flex-start !important; }
    [data-testid="stColumn"],
    [data-testid="stColumn"] > div,
    [data-testid="stVerticalBlock"],
    [data-testid="stElementContainer"] { min-width: 0 !important; max-width: 100% !important; }

    /* 핵심: segmented_control 바깥 래퍼의 고정 높이(36px)를 풀어주어야 2줄로 접힐 때 부모 카드 박스가 같이 늘어남 */
    [data-testid="stSegmentedControl"],
    [data-testid="stSegmentedControl"] > div,
    [data-baseweb="button-group"] {
        height: auto !important;
        min-height: 36px !important;
        flex-wrap: wrap !important;
        gap: 6px !important;
    }
    [data-baseweb="button-group"] button {
        height: 36px !important;
        border-radius: 8px !important;
        margin: 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
D = core.get()
ALL, CAND = C.RESULTS / "2_compare_all.csv", C.RESULTS / "2_compare_candidates.csv"
NAMES = {"logreg": ("로지스틱 회귀", "선형"), "rf": ("랜덤 포레스트", "배깅"), "lgbm": ("LightGBM", "부스팅"),
         "xgb": ("XGBoost", "부스팅"), "catboost": ("CatBoost", "부스팅"), "ens": ("앙상블", "앙상블")}
nm = lambda f: NAMES.get(f, (f, ""))[0]

_n = len(D["X_tr"]) + len(D["X_te"])
core.header(
    "모델 성능 비교",
    "예측 모델 성능 · 검증 결과",
    "예측 모델별 분류 성능 비교 · 검증 지표 및 주요 영향 변수 분석",
)
if not CAND.exists():
    st.warning("비교 결과 없음 → `python analysis/compare.py`")
    st.stop()
cand, alldf = pd.read_csv(CAND), pd.read_csv(ALL)
fams = [f for f in cand["family"] if f != "ens"]

options = ["전체 비교"] + [nm(f) for f in fams]
saved = st.query_params.get("model")
init_val = saved if saved in options else "전체 비교"

with core.controls("mdl", ""):
    view = st.segmented_control("모델", options, default=init_val) or init_val

if view == "전체 비교":
    st.query_params.pop("model", None)
else:
    st.query_params["model"] = view

core.gap()


def inline_legend(items, cols=None, top_gap=6):
    spans = []
    for kind, color, bold_txt, desc_txt in items:
        if kind == "bar":
            icon = f'<span style="display:inline-block; width:10px; height:10px; background:{color}; border-radius:3px; flex-shrink:0;"></span>'
        elif kind == "line":
            icon = f'<span style="display:inline-block; width:14px; height:3px; background:{color}; border-radius:2px; flex-shrink:0;"></span>'
        elif kind == "dash":
            icon = f'<span style="display:inline-block; width:14px; border-top:2px dashed {color}; flex-shrink:0;"></span>'
        elif kind == "dot":
            icon = f'<span style="display:inline-block; width:9px; height:9px; background:{color}; border-radius:50%; flex-shrink:0;"></span>'
        else:
            icon = ""

        label_html = f'<b style="color:#1E293B;">{bold_txt}</b> {desc_txt}'.strip() if bold_txt else desc_txt
        spans.append(
            f'<div style="display:inline-flex; align-items:center; gap:6px; min-width:0;">'
            f'{icon}<span>{label_html}</span></div>'
        )

    if cols is None and len(items) == 4:
        cols = 2

    if cols:
        wrap_style = (
            f"display:grid; grid-template-columns:repeat({cols}, minmax(0, 1fr)); "
            f"gap:6px 16px; align-items:center; margin-top:{top_gap}px; font-size:0.81rem; color:#475569; line-height:1.45;"
        )
    else:
        wrap_style = (
            f"display:flex; flex-wrap:wrap; gap:6px 16px; align-items:center; "
            f"margin-top:{top_gap}px; font-size:0.81rem; color:#475569; line-height:1.45;"
        )

    st.markdown(f'<div style="{wrap_style}">{"".join(spans)}</div>', unsafe_allow_html=True)


def cm_table(cm):
    cell = lambda v, t, bg, fg: (
        f'<td style="background:{bg};color:{fg};border-radius:12px;text-align:center;padding:1.05rem 0.6rem;border:none;width:44%;">'
        f'<div style="font-size:1.35rem;font-weight:800;line-height:1.2;">{v:,}</div>'
        f'<div style="font-size:.8rem;margin-top:3px;">{t}</div></td>'
    )
    th = f'style="text-align:center;color:{core.GRAY};font-size:0.8rem;font-weight:600;padding:0 0 2px 0;border:none;width:44%;"'
    row_lbl = f'style="color:{core.GRAY};font-size:0.8rem;font-weight:600;border:none;white-space:nowrap;width:1%;padding:0 4px 0 0;text-align:right;"'
    st.markdown(f'''<div style="width:100%; overflow-x:auto;">
<table style="width:100%;border-collapse:separate;border-spacing:8px;border:none;margin-top:2px;">
<tr><td style="border:none;width:1%;"></td><td {th}>예측: 유지</td><td {th}>예측: 이탈</td></tr>
<tr><td {row_lbl}>실제: 유지</td>{cell(cm["tn"], "정상 제외", "#EEF6FA", core.NAVY)}{cell(cm["fp"], "오탐 (불필요 연락)", "#EEF2F5", core.NAVY)}</tr>
<tr><td {row_lbl}>실제: 이탈</td>{cell(cm["fn"], "놓친 이탈자", "#FDE3E8", core.ink(core.RED))}{cell(cm["tp"], "잡아낸 이탈자", core.BRAND, core.NAVY)}</tr>
</table></div>''', unsafe_allow_html=True)


def perf_table(df):
    """좁은 창에서도 카드 바깥으로 삐져나가지 않도록 가로 스크롤 래퍼 적용"""
    th_style = "padding:8px 8px 10px 8px; border-bottom:1.5px solid #E2E8F0; color:#475569; font-weight:700; font-size:0.78rem; white-space:nowrap;"
    td_pad = "padding:9px 8px; vertical-align:middle; font-size:0.83rem; white-space:nowrap;"

    tr_html = []
    for _, r in df.iterrows():
        is_sel = (r["model"] == D["name"])
        row_style = (
            "background:#E3F5FC; border-top:1px solid #BAE6FD; border-bottom:1px solid #BAE6FD;"
            if is_sel else "border-bottom:1px solid #F1F5F9;"
        )
        fam_lbl = nm(r["family"])
        mdl_id = r["model"]

        tr_html.append(
            f'<tr style="{row_style}">'
            f'<td style="{td_pad} text-align:left; line-height:1.3;">'
            f'<div style="font-weight:700; color:#0F172A;">{fam_lbl}</div>'
            f'<div style="color:#64748B; font-size:0.74rem;">{mdl_id}</div>'
            f'</td>'
            f'<td style="{td_pad} text-align:right; font-weight:700; color:#0F172A;">{r["oof_pr_auc"]:.3f}</td>'
            f'<td style="{td_pad} text-align:right; color:#475569;">{r["oof_pr_auc_fold_std"]:.3f}</td>'
            f'<td style="{td_pad} text-align:right; color:#1E293B;">{r["oof_recall"]:.3f}</td>'
            f'<td style="{td_pad} text-align:right; color:#1E293B;">{r["oof_precision"]:.3f}</td>'
            f'<td style="{td_pad} text-align:right; color:#1E293B;">{r["oof_log_loss"]:.3f}</td>'
            f'<td style="{td_pad} text-align:right; color:#64748B;">{r["fit_sec"]:.2f}s</td>'
            f'</tr>'
        )

    table_html = (
        '<div style="width:100%; overflow-x:auto; -webkit-overflow-scrolling:touch;">'
        '<table style="width:100%; border-collapse:collapse; margin-top:4px;">'
        '<thead><tr>'
        f'<th style="{th_style} text-align:left;">모델</th>'
        f'<th style="{th_style} text-align:right;">PR-AUC ↑</th>'
        f'<th style="{th_style} text-align:right;">Fold 편차</th>'
        f'<th style="{th_style} text-align:right;">Recall</th>'
        f'<th style="{th_style} text-align:right;">Precision</th>'
        f'<th style="{th_style} text-align:right;">Log Loss ↓</th>'
        f'<th style="{th_style} text-align:right;">학습(초)</th>'
        '</tr></thead>'
        f'<tbody>{"".join(tr_html)}</tbody>'
        '</table>'
        '</div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)


if view == "전체 비교":
    c1, c2 = st.columns([1.45, 1])
    with c1, core.card("tbl"):
        core.title("모델별 최고 성능", f"계열별 교차검증(OOF) 최고 실험 · 분할 {len(D['X_tr'])/_n:.0%}:{len(D['X_te'])/_n:.0%}")
        perf_table(cand)
        best = cand.iloc[0]
        me = alldf.set_index("model").loc[D["name"]] if D["name"] in set(alldf["model"]) else best
        tie = cand["tie"].sum() > 1 if "tie" in cand else False
        why = ("후보 중 PR-AUC 1위" if best["model"] == D["name"] else
               f"1위와 차이({best['oof_pr_auc'] - me['oof_pr_auc']:.3f}) < Fold 편차 → 동률"
               if tie else f"1위는 {best['model']}")
        ens = (alldf["family"] == "ens").any()
        inline_legend([
            ("bar", "#BAE6FD", "강조 행", f"최종 모델 ({D['name']})"),
            ("none", "", "선정 근거", why),
            ("none", "", "앙상블", "후보 있음" if ens else "미채택 (개선폭 +0.01 미만)"),
            ("none", "", "↑ · ↓", "높을수록 · 낮을수록 좋음"),
        ], cols=2)

    with c2, core.card("bar"):
        core.title("PR-AUC 비교", "교차검증(OOF) 기준")
        b = (
            cand.sort_values("oof_pr_auc", ascending=False)
            .assign(
                name=lambda d: d["family"].map(nm),
                is_best=lambda d: d["model"] == D["name"],
            )
        )
        order = b["name"].tolist()
        base_rate = float(D["y_tr"].mean())

        ch = alt.Chart(b).mark_bar(cornerRadiusEnd=6, size=19).encode(
            y=alt.Y("name:N", sort=order, title=None,
                    axis=alt.Axis(labelFontSize=12, labelColor="#1E293B", labelPadding=8, ticks=False, domain=False)),
            x=alt.X("oof_pr_auc:Q", scale=alt.Scale(domain=[0, 0.62]), title=None,
                    axis=alt.Axis(gridColor="#F1F5F9", domainColor="#CBD5E1", tickCount=4, labelFontSize=11)),
            color=alt.condition(alt.datum.is_best, alt.value(core.CYAN), alt.value("#CBD5E1")),
        )
        txt_best = alt.Chart(b[b["is_best"]]).mark_text(
            align="left", dx=5, fontSize=12, fontWeight="bold", color="#0F172A"
        ).encode(
            y=alt.Y("name:N", sort=order),
            x=alt.X("oof_pr_auc:Q"),
            text=alt.Text("oof_pr_auc:Q", format=".3f"),
        )
        txt_other = alt.Chart(b[~b["is_best"]]).mark_text(
            align="left", dx=5, fontSize=12, fontWeight="normal", color="#64748B"
        ).encode(
            y=alt.Y("name:N", sort=order),
            x=alt.X("oof_pr_auc:Q"),
            text=alt.Text("oof_pr_auc:Q", format=".3f"),
        )
        rule = alt.Chart(pd.DataFrame({"x": [base_rate]})).mark_rule(
            strokeDash=[4, 3], strokeWidth=1.5, color=core.GRAY
        ).encode(x="x:Q")
        chart = (
            (ch + txt_best + txt_other + rule)
            .properties(height=196, padding={"left": 6, "right": 8, "top": 4, "bottom": 4})
            .configure_view(strokeWidth=0)
            .configure_axis(labelFont="Pretendard, sans-serif")
        )
        st.altair_chart(chart, width="stretch")

        inline_legend([
            ("bar", core.CYAN, "", f"최종 모델 ({nm(cand.iloc[0]['family'])})"),
            ("bar", "#CBD5E1", "", "비교 후보군"),
            ("dash", core.GRAY, "", f"무작위 기준선 ({base_rate:.3f})"),
        ])

    core.gap()
    c3, c4 = st.columns([1.2, 1])
    with c3, core.card("cm"):
        r = D["report"]["test"]
        n_test = sum(D["report"]["confusion"].values())
        core.title(f"최종 모델 검증 결과 · {D['name']}", f"평가 대상 {n_test:,}명")
        cm_table(D["report"]["confusion"])
        inline_legend([
            ("none", "", "Recall", f"{r['recall']:.3f} (실제 이탈자 탐지 비율)"),
            ("none", "", "Precision", f"{r['precision']:.3f} (이탈 예측 중 실제 이탈)"),
            ("none", "", "PR-AUC", f"{r['pr_auc']:.3f} (정밀도-재현율 면적)"),
            ("none", "", "임계값", f"{D['mid']:.3f} (OOF Recall 0.75 기준)"),
        ], cols=2)

    with c4, core.card("shap"):
        core.title("주요 이탈 요인 TOP 5", "예측 영향도 (SHAP)")
        top = core.global_importance(D["data"], D["name"]).head(5)
        st.markdown("".join(core.bar(core.label(c), f"{v * 100:.1f}%p", v / top.max(), core.CYAN) for c, v in top.items()),
                    unsafe_allow_html=True)
        n_test = sum(D["report"]["confusion"].values())
        inline_legend([
            ("bar", core.CYAN, "", "이탈 확률 평균 변화폭 (%p)"),
            ("none", "", "산출 표본", f"평가 대상 {n_test:,}명 중 5,000명"),
        ], top_gap=20)

else:
    fam = fams[[nm(f) for f in fams].index(view)]
    runs = alldf[alldf["family"] == fam].sort_values("oof_pr_auc", ascending=False)
    top_run = runs.iloc[0]
    has_final = (runs["model"] == D["name"]).any()

    sj = C.RESULTS / "1_scores" / f"{top_run['model']}.json"
    S = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}

    c1, c2 = st.columns([1.45, 1])
    with c1, core.card("runs"):
        core.title(f"{view} 실험", f"{NAMES.get(fam, ('', '-'))[1]} 계열 · {len(runs)}개 · PR-AUC 순")
        perf_table(runs)
        tied = bool(cand.set_index("model")["tie"].get(top_run["model"], False)) if "tie" in cand else False
        tag = "최종 모델 채택" if top_run["model"] == D["name"] else "최종 모델과 동률 · 미선택" if tied else "최종 후보 미선정"
        legend_items = []
        if has_final:
            legend_items.append(("bar", "#BAE6FD", "", "최종 채택 모델"))
        legend_items.append(("none", "", "최고 실험", f"{top_run['model']} ({tag})"))
        inline_legend(legend_items)

    with c2, core.card("params"):
        core.title("하이퍼파라미터", top_run["model"])
        if S.get("params"):
            chips = []
            for k, v in S["params"].items():
                fmt_v = f"{v:.4f}" if isinstance(v, float) and not v.is_integer() else str(v)
                chips.append(
                    f'<div style="display:flex; justify-content:space-between; align-items:center; gap:8px; '
                    f'padding:6px 10px; background:#F8FAFC; border:1px solid #F1F5F9; border-radius:8px; font-size:0.8rem; min-width:0;">'
                    f'<span style="color:#475569; font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{k}</span>'
                    f'<span style="color:#0F172A; font-weight:700; font-family:monospace; flex-shrink:0;">{fmt_v}</span>'
                    f'</div>'
                )
            st.markdown(
                f'<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:6px; margin-top:4px;">'
                f'{"".join(chips)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("저장된 파라미터 없음")

    core.gap()
    c3, c4 = st.columns([1.2, 1])
    with c3, core.card("oofcm"):
        thr = S.get("threshold")
        core.title(f"교차검증(OOF) 결과 · {top_run['model']}", f"학습 회원 {len(D['y_tr']):,}명 · 임계값 {thr:.3f}" if thr else "")
        try:
            p = core.load_preds(top_run["model"], "oof").loc[D["y_tr"].index]
            y, h = D["y_tr"], p >= thr
            cm_table({"tn": int((~h & (y == 0)).sum()), "fp": int((h & (y == 0)).sum()), "fn": int((~h & (y == 1)).sum()),
                      "tp": int((h & (y == 1)).sum())})
            inline_legend([
                ("none", "", "평가 원칙", "최종 검증은 채택 모델 1회만 수행 · 후보 비교는 OOF 기준"),
            ])
        except Exception:
            st.caption("OOF 예측 파일 없음")

    with c4, core.card("oofsum"):
        core.title("실험 요약 · OOF 성능", f"{top_run['model']} 기준")
        base_row = runs.iloc[-1]
        diff_pr = top_run["oof_pr_auc"] - base_row["oof_pr_auc"]
        diff_ll = top_run["oof_log_loss"] - base_row["oof_log_loss"]
        st.markdown(
            f'<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:10px; margin-top:6px;">'
            f'<div style="padding:12px; background:#F8FAFC; border-radius:10px;">'
            f'<div style="font-size:0.78rem; color:#64748B;">OOF PR-AUC</div>'
            f'<div style="font-size:1.25rem; font-weight:800; color:#0F172A; margin-top:2px;">{top_run["oof_pr_auc"]:.3f}</div>'
            f'<div style="font-size:0.76rem; color:#0097B2; margin-top:2px;">최저 실험 대비 {diff_pr:+.3f}</div>'
            f'</div>'
            f'<div style="padding:12px; background:#F8FAFC; border-radius:10px;">'
            f'<div style="font-size:0.78rem; color:#64748B;">OOF Log Loss</div>'
            f'<div style="font-size:1.25rem; font-weight:800; color:#0F172A; margin-top:2px;">{top_run["oof_log_loss"]:.3f}</div>'
            f'<div style="font-size:0.76rem; color:#475569; margin-top:2px;">최저 실험 대비 {diff_ll:+.3f}</div>'
            f'</div>'
            f'<div style="padding:12px; background:#F8FAFC; border-radius:10px;">'
            f'<div style="font-size:0.78rem; color:#64748B;">OOF Recall / Precision</div>'
            f'<div style="font-size:1.1rem; font-weight:700; color:#0F172A; margin-top:4px;">{top_run["oof_recall"]:.3f} / {top_run["oof_precision"]:.3f}</div>'
            f'</div>'
            f'<div style="padding:12px; background:#F8FAFC; border-radius:10px;">'
            f'<div style="font-size:0.78rem; color:#64748B;">학습 소요 시간</div>'
            f'<div style="font-size:1.1rem; font-weight:700; color:#0F172A; margin-top:4px;">{top_run["fit_sec"]:.2f}초</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )