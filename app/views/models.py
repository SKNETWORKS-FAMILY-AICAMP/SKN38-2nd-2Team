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

D = core.get()
ALL, CAND = C.RESULTS / "2_compare_all.csv", C.RESULTS / "2_compare_candidates.csv"
NAMES = {"logreg": ("로지스틱 회귀", "선형"), "rf": ("랜덤 포레스트", "배깅"), "lgbm": ("LightGBM", "부스팅"),
         "xgb": ("XGBoost", "부스팅"), "ens": ("앙상블", "앙상블")}
nm = lambda f: NAMES.get(f, (f, ""))[0]

core.header("모델 성능 비교", "예측 모델 성능 · 검증 결과",
            f"같은 데이터·같은 분할(train {len(D['X_tr']) / (len(D['X_tr']) + len(D['X_te'])):.0%} / test {len(D['X_te']) / (len(D['X_tr']) + len(D['X_te'])):.0%}) 기준 모델 비교 및 최종 모델 선정 근거 · 비교 점수 = 교차검증(OOF), test = 최종 모델 1회",
            nxt="")
if not CAND.exists():
    st.warning("비교 결과 없음 → `python analysis/compare.py`")
    st.stop()
cand, alldf = pd.read_csv(CAND), pd.read_csv(ALL)
fams = [f for f in cand["family"] if f != "ens"]

with core.controls("mdl", "⚙️ 보기"):
    view = st.segmented_control("모델", ["전체 비교"] + [nm(f) for f in fams], default="전체 비교") or "전체 비교"
core.gap()


def cm_table(cm, caption):
    """혼동 행렬 (잡아낸 이탈자 = 브랜드색 위 진한 글자)"""
    cell = lambda v, t, bg, fg: (f'<td style="background:{bg};color:{fg};border-radius:12px;text-align:center;padding:1rem;border:none">'
                                 f'<div style="font-size:1.4rem;font-weight:800">{v:,}</div><div style="font-size:.82rem">{t}</div></td>')
    th = f'style="text-align:center;color:{core.GRAY};border:none"'
    st.markdown(f'''<table style="width:100%;border-collapse:separate;border-spacing:8px;border:none">
<tr><td style="border:none"></td><td {th}>예측: 남음</td><td {th}>예측: 떠남</td></tr>
<tr><td style="color:{core.GRAY};border:none">실제: 남음</td>{cell(cm["tn"], "맞게 제외", "#EEF6FA", core.NAVY)}{cell(cm["fp"], "헛걸음 (괜히 연락)", "#EEF2F5", core.NAVY)}</tr>
<tr><td style="color:{core.GRAY};border:none">실제: 떠남</td>{cell(cm["fn"], "놓친 이탈자", "#FDE3E8", core.ink(core.RED))}{cell(cm["tp"], "잡아낸 이탈자", core.BRAND, core.NAVY)}</tr>
</table>''', unsafe_allow_html=True)
    st.caption(caption)


def perf_table(df):
    t = df.assign(모델=df["family"].map(nm) + " · " + df["model"])
    t = t[["모델", "oof_pr_auc", "oof_pr_auc_fold_std", "oof_recall", "oof_precision", "oof_log_loss", "fit_sec"]]
    t.columns = ["모델", "PR-AUC ↑", "흔들림(±)", "Recall", "Precision", "Log Loss ↓", "학습(초)"]
    st.dataframe(t.style.format(precision=3).apply(
        lambda r: ["background-color:#E3F5FC;font-weight:700" if r["모델"].endswith(" · " + D["name"]) else ""] * len(r), axis=1),
        hide_index=True, width="stretch")


if view == "전체 비교":
    c1, c2 = st.columns([1.6, 1])
    with c1, core.card("tbl"):
        core.title("모델별 최고 성능", "파란 줄 = 최종 모델 · PR-AUC 높을수록, Log Loss 낮을수록 좋음")
        perf_table(cand)
        best = cand.iloc[0]
        me = alldf.set_index("model").loc[D["name"]] if D["name"] in set(alldf["model"]) else best
        tie = cand["tie"].sum() > 1 if "tie" in cand else False
        why = ("후보 중 PR-AUC 1위" if best["model"] == D["name"] else
               f"1위와 차이({best['oof_pr_auc'] - me['oof_pr_auc']:.3f})가 흔들림(±{me['oof_pr_auc_fold_std']:.3f})보다 작아 동률 → "
               "Log Loss·속도·해석이 나은 쪽 선택" if tie else f"1위는 {best['model']}")
        ens = (alldf["family"] == "ens").any()
        st.markdown(f'<div class="note">⭐ <b>최종 모델 {D["name"]}</b> — {why}'
                    f'<br>앙상블 {"후보 있음" if ens else "미채택 (섞어도 +0.01 미만 개선)"}</div>', unsafe_allow_html=True)
    with c2, core.card("bar"):
        core.title("PR-AUC 비교", f"점선 = 아무렇게나 찍을 때 {D['y_tr'].mean():.2f}")
        b = cand.assign(name=cand["family"].map(nm))
        ch = alt.Chart(b).mark_bar(cornerRadiusEnd=6, size=18, color=core.CYAN).encode(
            y=alt.Y("name:N", sort="-x", title=None), x=alt.X("oof_pr_auc:Q", scale=alt.Scale(domain=[0, 1]), title=None))
        txt = ch.mark_text(align="left", dx=4, fontWeight="bold", color=core.NAVY).encode(text=alt.Text("oof_pr_auc:Q", format=".3f"))
        rule = alt.Chart(pd.DataFrame({"x": [D["y_tr"].mean()]})).mark_rule(strokeDash=[4, 3], color=core.GRAY).encode(x="x:Q")
        st.altair_chart((ch + txt + rule).properties(height=max(120, 45 * len(b))), use_container_width=True)
    core.gap()
    c3, c4 = st.columns([1.2, 1])
    with c3, core.card("cm"):
        r = D["report"]["test"]
        core.title(f"최종 모델 test 결과 · {D['name']}", f"처음 보는 회원 {sum(D['report']['confusion'].values()):,}명")
        cm_table(D["report"]["confusion"], f"실제 이탈자의 {r['recall']:.0%}를 잡고, 연락한 회원 중 {r['precision']:.0%}가 실제 이탈 "
                                           f"(PR-AUC {r['pr_auc']:.3f} · 임계값 {D['mid']:.3f})")
    with c4, core.card("shap"):
        core.title("모델이 본 이탈 요인 TOP 8", "평균 |SHAP| = 이탈 확률을 평균 몇 %p 움직였나")
        top = core.global_importance(D["data"], D["name"]).head(8)
        st.markdown("".join(core.bar(core.label(c), f"{v * 100:.1f}%p", v / top.max(), core.CYAN) for c, v in top.items()),
                    unsafe_allow_html=True)
        st.caption("test 회원 5,000명 표본 · 회원별 이유는 회원 위험 진단에서")
else:
    fam = fams[[nm(f) for f in fams].index(view)]
    runs = alldf[alldf["family"] == fam].sort_values("oof_pr_auc", ascending=False)
    top_run = runs.iloc[0]
    c1, c2 = st.columns([1.6, 1])
    with c1, core.card("runs"):
        core.title(f"{view} 실험", f"{NAMES.get(fam, ('', '-'))[1]} 계열 · 실험 {len(runs)}개 · 위가 최고")
        perf_table(runs)
        tied = bool(cand.set_index("model")["tie"].get(top_run["model"], False)) if "tie" in cand else False
        tag = "⭐ 최종 모델" if top_run["model"] == D["name"] else "최종 모델과 동률이었지만 선택 안 됨" if tied else "최종 후보에서 밀림"
        st.markdown(f'<div class="note">{view} 최고 실험 <b>{top_run["model"]}</b> · {tag}</div>', unsafe_allow_html=True)
    with c2, core.card("params"):
        sj = C.RESULTS / "1_scores" / f"{top_run['model']}.json"
        S = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}
        core.title("하이퍼파라미터", top_run["model"])
        if S.get("params"):
            st.dataframe(pd.DataFrame(S["params"].items(), columns=["이름", "값"]).astype(str), hide_index=True, width="stretch")
        else:
            st.caption("저장된 파라미터 없음")
    core.gap()
    with core.card("oofcm"):
        thr = S.get("threshold")
        core.title(f"교차검증(OOF) 결과 · {top_run['model']}", f"학습 회원 {len(D['y_tr']):,}명 · 임계값 {thr:.3f}" if thr else "")
        try:
            p = core.load_preds(top_run["model"], "oof").loc[D["y_tr"].index]
            y, h = D["y_tr"], p >= thr
            cm_table({"tn": int((~h & (y == 0)).sum()), "fp": int((h & (y == 0)).sum()), "fn": int((~h & (y == 1)).sum()),
                      "tp": int((h & (y == 1)).sum())},
                     "test 점수는 최종 모델만 공개 (팀 규칙: test는 마지막에 1번만 사용) → 모델끼리는 OOF로 비교")
        except Exception:
            st.caption("OOF 예측 파일 없음")
