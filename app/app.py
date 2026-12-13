"""KKBox 이탈 예측 앱
연결: results/{데이터}/3_final/ (최종 모델) · _preds/ (OOF·test 확률) · 2_compare_* (모델 비교)

메뉴 (core.MENU · 사이드바) → 페이지 (app/views/)   ※ 페이지별 정리: docs/APP_GUIDE.md
  01 이탈 현황 대시보드      dashboard  전체 이탈률 · 위험 등급 분포 · 주요 원인 · 영향 변수 · 리텐션 발송 현황
  02 이탈 원인 및 패턴 분석  patterns   그룹별·구간별 이탈률 · 가설 검증표
  03 이탈 위험 회원 관리     risk_list  위험 회원 목록 · 필터 · CSV · 선택 → 진단/액션
                             diagnose   회원 상세 진단: 확률 · 유지 회원 비교 · SHAP 요인 · 대책 · 값 바꿔 보기
  04 리텐션 전략 및 캠페인   action     원인별 대상 → 대책 → 메시지 생성 · 수정 → 점검 → 발송(기록)
                             campaign   대상 범위 · 비용 · 회복률 → 예상 순이익 · 수단별 추천 범위
  05 모델 관리 (관리자)      models     모델별 성능 · 최종 모델 test 결과 · 실험·하이퍼파라미터
"""
import sys
import base64
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from app import core

st.set_page_config(page_title="KKBox 이탈 예측", page_icon="🎵", layout="wide")
st.markdown(core.CSS, unsafe_allow_html=True)

# ── 페이지 등록 ──  (메뉴 묶음 = core.MENU)
PAGES = [st.Page("views/dashboard.py", title="이탈 현황", icon=":material/dashboard:", default=True),
         st.Page("views/patterns.py", title="이탈 패턴 분석", icon=":material/insights:"),
         st.Page("views/risk_list.py", title="위험 회원 목록", icon=":material/group:"),
         st.Page("views/diagnose.py", title="회원 상세 진단", icon=":material/person_search:", url_path="diagnose"),
         st.Page("views/action.py", title="리텐션 액션", icon=":material/lightbulb:"),
         st.Page("views/campaign.py", title="캠페인 예산", icon=":material/payments:"),
         st.Page("views/models.py", title="모델 성능 비교", icon=":material/model_training:", url_path="models")]
st.session_state["pages"] = by = {p.title: p for p in PAGES}
pg = st.navigation(PAGES, position="hidden")
ICON_PATH = Path(__file__).parent / "image" / "stay-tune_icon.png"
_icon_b64 = base64.b64encode(ICON_PATH.read_bytes()).decode() if ICON_PATH.exists() else ""
MENU_ICON = {"01": ":material/dashboard:", "02": ":material/insights:", "03": ":material/group:",
             "04": ":material/campaign:", "05": ":material/model_training:"}

# ── 선택한 데이터·모델 먼저 로드 (사이드바 깜빡임 방지) ──
D = core.get()
r = D["report"]["test"]

# ── 사이드바: 브랜드 · 메뉴 ──
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:12px; margin-top:-33px; padding:0 2px 14px 2px;">
        <img src="data:image/png;base64,{_icon_b64}" style="width:42px; height:42px; border-radius:10px; flex-shrink:0;" />
        <div style="line-height:1.3;">
            <div style="color:#FFFFFF; font-size:19px; font-weight:700; letter-spacing:-0.3px;">Stay Tune</div>
            <div style="color:#94A3B8; font-size:10.5px; margin-top:3px;">구독형 음악 서비스<br>고객 이탈 예측 분석 시스템</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    for group, items in core.MENU:
        st.markdown(f'<div class="nav-h">{group}</div>', unsafe_allow_html=True)
        for num, menu, pages in items:
            with st.container(key=f"nav_{'on' if pg.title in pages else num}"):
                st.page_link(by[pages[0]], label=f"{num}  {menu}", icon=MENU_ICON[num], width="stretch")

    src = st.container(key="srcbox")
    with src:
        st.markdown(f"""
        <div style="
            padding: 8px 10px;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
            font-size: 0.76rem;
            line-height: 1.4;
        ">
            <div style="display:flex; align-items:center; gap:6px; margin-bottom:5px;">
                <span style="width:7px; height:7px; border-radius:50%; background:#00C8E0; flex-shrink:0;"></span>
                <span style="color:#F8FAFC; font-weight:700; font-family:monospace; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{D['name']}</span>
            </div>
            <div style="display:flex; justify-content:space-between; color:#94A3B8; border-top:1px solid rgba(255,255,255,0.06); padding-top:4px;">
                <span>예측 대상</span>
                <span style="color:#E2E8F0; font-weight:600;">{len(D['X_te']):,}명</span>
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:6px; margin-top:4px; padding-top:4px; border-top:1px solid rgba(255,255,255,0.06);">
                <div>
                    <div style="font-size:0.67rem; color:#64748B;">test PR-AUC</div>
                    <div style="color:#00C8E0; font-weight:700; font-size:0.8rem;">{r['pr_auc']:.3f}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.67rem; color:#64748B;">test Recall</div>
                    <div style="color:#E2E8F0; font-weight:700; font-size:0.8rem;">{r['recall']:.2f}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        opts = core.datasets()
        if opts:
            st.selectbox("데이터 소스", opts, key="data", help="바꾸면 모든 페이지가 그 데이터의 최종 모델로 바뀜")

# ── 선택한 페이지 실행 ──
pg.run()