"""KKBox 이탈 예측 앱 | 담당: 승화
실행: source .venv/bin/activate → streamlit run app/app.py   (가상환경 필수, 데이터는 사이드바에서 선택)
연결: results/{데이터}/3_final/ (최종 모델) · _preds/ (OOF·test 확률) · 2_compare_* (모델 비교)

메뉴 (core.MENU · 사이드바) → 페이지 (app/views/)   ※ 페이지별 정리: docs/APP_GUIDE.md
  01 이탈 현황 대시보드      dashboard  전체 이탈률 · 위험 등급 분포 · 주요 원인 · 영향 변수 · 리텐션 발송 현황
  02 이탈 위험 회원 관리     risk_list  위험 회원 목록 · 필터 · CSV · 선택 → 진단/액션
                             diagnose   회원 상세 진단: 확률 · 유지 회원 비교 · SHAP 요인 · 대책 · 값 바꿔 보기
  03 이탈 원인 및 패턴 분석  patterns   그룹별·구간별 이탈률 · 가설 검증표
  04 리텐션 전략 및 캠페인   action     원인별 대상 → 대책 → 메시지 생성 · 수정 → 점검 → 발송(기록)
                             campaign   대상 범위 · 비용 · 회복률 → 예상 순이익 · 수단별 추천 범위
  05 모델 관리 (관리자)      models     모델별 성능 · 최종 모델 test 결과 · 실험·하이퍼파라미터
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from app import core

st.set_page_config(page_title="KKBox 이탈 예측", page_icon="🎵", layout="wide")
st.markdown(core.CSS, unsafe_allow_html=True)

# ── 페이지 등록 ──  (메뉴 묶음 = core.MENU)
PAGES = [st.Page("views/dashboard.py", title="이탈 현황", icon=":material/dashboard:", default=True),
         st.Page("views/risk_list.py", title="위험 회원 목록", icon=":material/group:"),
         st.Page("views/diagnose.py", title="회원 상세 진단", icon=":material/person_search:", url_path="diagnose"),
         st.Page("views/patterns.py", title="이탈 패턴 분석", icon=":material/insights:"),
         st.Page("views/action.py", title="리텐션 액션", icon=":material/lightbulb:"),
         st.Page("views/campaign.py", title="캠페인 예산", icon=":material/payments:"),
         st.Page("views/models.py", title="모델 성능 비교", icon=":material/model_training:", url_path="models")]
st.session_state["pages"] = by = {p.title: p for p in PAGES}
pg = st.navigation(PAGES, position="hidden")
MENU_ICON = {"01": ":material/dashboard:", "02": ":material/group:", "03": ":material/insights:",
             "04": ":material/campaign:", "05": ":material/model_training:"}

# ── 사이드바: 브랜드 · 메뉴 (메뉴 = 첫 페이지로 이동, 하위 페이지는 각 페이지 상단 탭) ──
with st.sidebar:
    st.markdown('<div class="brand"><div class="ic">♪</div><div class="t">KKBOX Churn Intelligence'
                '<small>이탈 예측 · 리텐션</small></div></div>', unsafe_allow_html=True)
    for group, items in core.MENU:
        st.markdown(f'<div class="nav-h">{group}</div>', unsafe_allow_html=True)
        for num, menu, pages in items:
            with st.container(key=f"nav_{'on' if pg.title in pages else num}"):
                st.page_link(by[pages[0]], label=f"{num}  {menu}", icon=MENU_ICON[num], width="stretch")
    st.divider()
    opts = core.datasets()  # 최종 모델이 있는 데이터만 (results/{데이터}/3_final/)
    if opts:
        st.selectbox("데이터", opts, key="data", help="바꾸면 모든 페이지가 그 데이터의 최종 모델로 바뀜")

# ── 선택한 페이지 실행 (페이지별 입력은 사이드바 메뉴 아래에 붙음) ──
D = core.get()
pg.run()

# ── 사이드바 하단: 모델 정보 ──
with st.sidebar:
    st.divider()
    r = D["report"]["test"]
    st.caption(f"모델 {D['name']} · {D['data']} · 회원 {len(D['X_tr']) + len(D['X_te']):,}명  \n"
               f"test PR-AUC {r['pr_auc']:.3f} · Recall {r['recall']:.2f} · 임계값 {D['mid']:.3f}  \n"
               "※ 회원 수·이탈률·성능은 실측 / 캠페인 비용·회복률·메시지는 가정값")
