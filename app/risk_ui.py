from html import escape
from pathlib import Path

import streamlit as st

from app import core

assets = Path(__file__).parent
table = st.components.v2.component('risk_members', html='<div id="members"></div>',
                                   js=(assets / 'risk_table.js').read_text(encoding='utf8'))


def trend_label(rate):
    if rate == 0:
        return '변동 없음'
    return f'{rate:+.0%} ' + ('감소' if rate < 0 else '증가')


def members(data, features, frame, pages):
    st.html(assets / 'risk.css')
    core.top('위험 회원 목록')
    st.html(f'<div class="risk-title">이탈 위험 회원 목록</div><div class="source">기준 데이터: {escape(data["data"])}</div>')
    with st.container(key='risk_filters', horizontal=True):
        st.html('<div style="font-size:13px">필터:</div>', width='content')
        tier = st.segmented_control('위험도', ['고위험', '중위험', '전체'], default='고위험') or '전체'
        renewal = st.selectbox('자동갱신', ['전체', '켬', '끔'], width=82, disabled='자동갱신' not in frame)
        strategy = st.selectbox('리턴 대책 (리텐션 실행)', ['전체', *sorted(frame['추천 대책'].dropna().unique())], width=184)
        query = st.text_input('회원 ID 검색', placeholder='검색어 입력', width=180).strip()
    view = frame
    for column, value in [('위험도', tier), ('자동갱신', renewal), ('추천 대책', strategy)]:
        if value != '전체':
            view = view[view[column].eq(value)]
    if query:
        view = view[view.index.astype(str).str.startswith(query)]
    view = view.copy()
    subset = features.loc[view.index]
    view['미청취 경과'] = view.get('청취 공백')
    view['최근 청취량'] = None
    if {'secs_14d_sum', 'secs_trend_14d'} <= set(subset):
        previous = subset.secs_14d_sum - subset.secs_trend_14d
        change = subset.secs_trend_14d / previous.where(previous > 0)
        view['최근 청취량'] = change.map(trend_label, na_action='ignore')
    view['요금제'] = subset.last_plan_days.map(lambda days: f'{days:.0f}일권', na_action='ignore') if 'last_plan_days' in subset else None
    view['조치 상태'] = '확인 불가'
    controls = st.container(key='risk_actions', horizontal=True, vertical_alignment='center')
    state = st.session_state
    scope = (data['data'], data['name'], tier, renewal, strategy, query)
    if state.get('risk_scope') != scope:
        state.update(risk_scope=scope, risk_checked=[], risk_page=1)
    start = (state.get('risk_page', 1) - 1) * 100
    shown = view.iloc[start:start + 100]
    columns = ['이탈 확률', '위험도', '미청취 경과', '최근 청취량', '요금제', '추천 대책', '조치 상태']
    rows = shown[columns].fillna('—').values.tolist()
    for member, row in zip(shown.index, rows):
        row.insert(0, core.short(member))
    event = table(data={'rows': rows, 'count': len(view), 'start': start, 'checked': state.risk_checked},
                  key='risk_members', on_pick_change=lambda: None)
    if event.pick is not None:
        state.risk_checked = event.pick
    picked = list(view.index[state.risk_checked]) if state.risk_checked else []
    target = view.loc[picked] if picked else view
    eligible = target.index[target['위험도'].ne('저위험')]
    with controls:
        st.markdown(f'선택: 대상 회원 **{len(target):,}명**')
        st.download_button('CSV 다운로드', target.to_csv(index_label='msno').encode('utf-8-sig'), 'risk_members.csv', icon=':material/download:', disabled=view.empty)
        if st.button(f'리텐션 캠페인 실행하기 ({len(eligible):,}명)', type='primary', icon=':material/send:', disabled=not len(eligible), help='고·중위험 회원을 캠페인 설정으로 넘깁니다. 즉시 발송되지 않습니다.'):
            state['picked'] = list(eligible)
            st.switch_page(pages['리텐션 액션'])
    if len(view) > 100:
        st.number_input('페이지', 1, (len(view)+99)//100, key='risk_page', width=120)
    st.caption('최근 청취량: 직전 14일 대비 최근 14일 변화율 · 회원별 발송 이력이 없어 조치 상태는 확인할 수 없습니다.')
    return picked
