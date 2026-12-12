"""운영 모델의 전체 회원 예측 결과와 고·중위험 회원의 주요 예측 신호."""

import pandas as pd
import streamlit as st

from app import core

D = core.get()
_, probabilities, tiers = core.prediction_population(D["data"], D["name"])
risk = probabilities.loc[tiers.ne("저위험")]

core.header("모델 성능 비교", "운영 모델 · 예측 현황",
            f"{D['name']} · 전체 회원 {len(probabilities):,}명 분류 · 고·중위험 예측 대상 {len(risk):,}명")

k1, k2, k3 = st.columns(3)
with k1:
    core.kpi("고·중위험 예측 대상", f"{len(risk):,}명")
with k2:
    core.kpi("대상 평균 이탈 예측 확률", f"{risk.mean():.1%}" if not risk.empty else "—")
with k3:
    core.kpi("대상 예상 이탈 인원", f"약 {risk.sum():,.0f}명", "대상 회원별 이탈 예측 확률의 합계")
core.gap()

left, right = st.columns(2)
with left, core.card("model_tiers"):
    core.title("위험 등급별 예측 결과", "기존 모델의 위험 등급 기준 적용")
    summary = probabilities.groupby(tiers).agg(인원="size", 평균="mean").reindex(["고위험", "중위험", "저위험"])
    summary["인원"] = summary["인원"].fillna(0).astype(int)
    summary["평균 이탈 예측 확률"] = summary.pop("평균").map(lambda p: f"{p:.1%}" if pd.notna(p) else "—")
    st.dataframe(summary.rename_axis("위험 등급").reset_index(), hide_index=True, width="stretch")
    st.caption(f"고위험 {D['high']:.2%} 이상 · 중위험 {D['mid']:.2%} 이상~{D['high']:.2%} 미만")
with right, core.card("shap"):
    core.title("주요 예측 신호", f"고·중위험 예측 대상에서 최대 5,000명 표본 · 평균 절대 SHAP")
    top = core.global_importance(D["data"], D["name"]).head(8)
    if not top.empty and top.max() > 0:
        st.html("".join(core.bar(core.label(column), f"{value * 100:.1f}%p", value / top.max(), core.CYAN)
                        for column, value in top.items()))
    else:
        st.info("표시할 예측 신호가 없습니다.")

with core.card("model_parameters"):
    core.title("운영 모델 설정", D["name"])
    models = D["final"]["models"]
    components = D["final"]["components"]
    chosen = st.selectbox("구성 모델", list(components))
    st.caption(f"예측 반영 가중치 {components[chosen]:.1%} · 사용 변수 {len(D['final']['columns'][chosen])}개")
    parameters = models[chosen].get_params(deep=False)
    if parameters:
        st.dataframe(pd.DataFrame([(name, str(value)) for name, value in parameters.items()],
                                  columns=["항목", "값"]), hide_index=True, width="stretch")
