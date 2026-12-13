"""리텐션 액션 › 메시지 생성 · 발송 전 점검 · 발송 기록
generate(ctx, seed)  Claude API(claude-opus-5-5)로 채널별 제목·본문 생성 → 패키지·인증 없으면 규칙 기반 템플릿으로 대체 (화면에 생성 방식 표시)
check(texts, ben)    발송 전 점검: 허용 혜택 범위 초과 · 과장·압박 표현 · 개인정보
send / load          발송 확정 → results/{데이터}/send_log.json 에 발송 요청 기록 (푸시·이메일 시스템 연동 전: 기록만, 실제 전송 없음)
인증: `ant auth login` 또는 ANTHROPIC_API_KEY  (선택 패키지: pip install anthropic)
"""
import json
import re
from datetime import datetime
from common import config as C

MODEL = "claude-opus-5-5"
BENEFIT = {"제공 안 함": "", "3개월 30% 할인 쿠폰": "3개월간 30% 할인", "첫 달 50% 할인": "첫 달 50% 할인",
           "7일 무료 감상권": "7일 무료 감상권", "다음 결제 1개월 할인": "다음 결제 1개월 할인"}  # 정책: 1개월 요금 상당 이하
BENEFIT_COST = {"제공 안 함": 0, "3개월 30% 할인 쿠폰": 134, "첫 달 50% 할인": 75, "7일 무료 감상권": 35, "다음 결제 1개월 할인": 149}  # 사용 1명당 NT$ (월 149 기준)
TONE = {
    "친근한 톤": "부드럽고 다정한 구어체(~해요, ~어때요)로 부담 없이 말을 거는 안내 문체",
    "정중한 톤": "신뢰감을 주는 공식 안내체(~입니다, ~하시기 바랍니다)로 명확히 전달하는 문체",
    "간결한 톤": "군더더기 없이 핵심만 짧게 전달하는 단문 요약체",
    "긴급 강조 톤": "만료 임박과 혜택 종료를 환기해 즉각적인 행동을 유도하는 강조 문체",
}
BANNED = ["마지막 기회", "무조건", "지금 안 하면", "100%", "놓치면 후회", "평생"]
OVER = ["2개월", "3개월", "6개월", "12개월", "무료 체험", "공짜"]  # 1개월 초과 혜택 표현

# ── 규칙 기반 템플릿: 원인별 (푸시 제목, 푸시 본문, 이메일 제목, 이메일 본문) 변형 ──
TPL = {
    "auto": [("구독 갱신 일정을 확인하세요", "멤버십 만료가 다가오고 있습니다. 자동갱신을 설정하면 끊김 없이 음악을 이용할 수 있습니다.",
              "멤버십 만료 안내 및 자동갱신 설정 방법", "회원님의 KKBOX 멤버십 만료일이 다가오고 있습니다. 자동갱신을 설정하시면 별도 결제 절차 없이 이용이 이어집니다."),
             ("끊김 없는 음악 감상을 이어가세요", "자동갱신을 켜 두면 만료 걱정 없이 계속 들을 수 있습니다.",
              "자동갱신으로 멤버십을 간편하게 유지하세요", "자동갱신을 설정하면 만료일마다 다시 결제할 필요가 없습니다. 앱의 [내 계정]에서 설정할 수 있습니다.")],
    "gap": [("새로운 추천 플레이리스트가 도착했습니다", "최근 청취 취향을 바탕으로 플레이리스트를 준비했습니다.",
             "회원님을 위한 이번 주 추천 음악", "최근 청취 기록을 바탕으로 새 플레이리스트를 준비했습니다. 앱에서 바로 확인해 보세요."),
            ("이번 주 신곡을 확인해 보세요", "좋아하실 만한 신곡과 플레이리스트가 업데이트되었습니다.",
             "놓치신 이번 주 신곡 소식", "관심 장르의 신곡과 인기 플레이리스트가 업데이트되었습니다.")],
    "drop": [("취향에 맞는 음악을 새로 골랐습니다", "청취 기록을 바탕으로 추천 목록을 업데이트했습니다.",
              "회원님 취향 기반 추천이 업데이트되었습니다", "청취 기록을 분석해 새로운 추천 곡과 플레이리스트를 준비했습니다.")],
    "cancel": [("더 나은 서비스를 위해 의견을 들려주세요", "이용 중 불편했던 점을 알려주시면 서비스 개선에 반영하겠습니다.",
                "KKBOX 이용 경험 설문 안내", "이용 중 불편하셨던 점을 짧은 설문으로 알려주세요. 회원님께 맞는 요금제 안내도 함께 드립니다.")],
    "plan": [("이용 중인 요금제 만료 안내", "요금제 만료 전 다음 이용 방법을 확인해 보세요.",
              "요금제 만료 안내 및 연장 방법", "현재 이용 중인 요금제의 만료일이 다가오고 있습니다. 연장 방법과 요금제 옵션을 안내드립니다.")],
    "pay": [("결제 수단 등록 안내", "자동결제를 등록하면 만료 시 별도 결제 없이 이용이 이어집니다.",
             "자동결제 등록 방법 안내", "결제 수단을 등록해 두시면 만료일에 별도 결제 절차 없이 이용할 수 있습니다.")],
    "price": [("다시 시작하기 좋은 때입니다", "회원님을 위한 구독 혜택을 확인해 보세요.",
               "구독 혜택 안내", "회원님께 제공되는 구독 혜택과 요금제 옵션을 안내드립니다.")],
    "tenure": [("KKBOX 200% 활용 가이드", "추천·가사·오프라인 재생 등 주요 기능을 안내합니다.",
                "처음 오신 회원님을 위한 KKBOX 이용 가이드", "추천 플레이리스트, 가사 보기, 오프라인 재생 등 주요 기능을 소개합니다.")],
    "etc": [("이번 주 음악 소식", "새로운 음악과 플레이리스트가 업데이트되었습니다.",
             "이번 주 KKBOX 음악 소식", "새 플레이리스트와 신곡 소식을 전해 드립니다.")],
}


def _apply_tone(tone, pt, pb, et, eb, ben_text):
    """선택한 4가지 톤에 맞춰 제목과 본문 말투·구조 변환"""
    if tone == "친근한 톤":
        pt = pt.replace("하세요", "해 보세요").replace("안내", "소식") + " 🎵"
        pb = (pb.replace("다가오고 있습니다.", "다가오고 있어요.")
                .replace("이용할 수 있습니다.", "계속 들을 수 있어요!")
                .replace("준비했습니다.", "준비했어요.")
                .replace("업데이트되었습니다.", "업데이트됐어요!")
                .replace("안내합니다.", "알려드려요."))
        if ben_text:
            pb += f" 지금 {ben_text} 혜택도 챙겨보세요!"
            eb += f"\n\n🎁 특별 혜택: {ben_text} (앱에서 바로 적용할 수 있어요)"

    elif tone == "정중한 톤":
        et = f"[KKBOX] {et}"
        if ben_text:
            pb += f" 아울러 회원님께 {ben_text} 혜택이 제공됩니다."
            eb += f"\n\n■ 제공 혜택: {ben_text} (상세 적용 조건은 앱 내 안내 참조)"

    elif tone == "간결한 톤":
        pt = f"[KKBOX] {pt.replace('세요', '기').replace('안내', '알림')}"
        pb = pb.split(".")[0] + "."
        if ben_text:
            pb += f" ({ben_text} 적용)"
            eb = f"{eb.split('.')[0]}.\n\n• 적용 혜택: {ben_text}"

    elif tone == "긴급 강조 톤":
        pt = f"[만료 임박] {pt}"
        pb = f"혜택 및 이용 기간 종료 전 확인하세요! {pb}"
        et = f"[중요 안내] {et}"
        if ben_text:
            pb += f" 지금 확인 시 {ben_text} 혜택이 적용됩니다."
            eb += f"\n\n⏰ 기간 한정 안내: 만료 전 설정 완료 시 '{ben_text}' 혜택이 즉시 적용됩니다."

    return pt, pb, et, eb


def _rule(ctx, seed):
    v = TPL.get(ctx["cause"], TPL["etc"])
    pt, pb, et, eb = v[seed % len(v)]
    b = BENEFIT[ctx["benefit"]]
    pt, pb, et, eb = _apply_tone(ctx["tone"], pt, pb, et, eb, b)
    eb += "\n\n구독 해지는 앱 [내 계정 > 구독 관리]에서 언제든 가능합니다."
    out = {"앱 푸시": {"제목": pt, "본문": pb}, "이메일": {"제목": et, "본문": eb},
           "카카오 알림톡": {"제목": pt, "본문": pb + "\n수신 거부: 채널 차단"}, "문자(SMS/LMS)": {"제목": pt, "본문": f"[KKBOX] {pb}"}}
    return {k: out[k] for k in ctx["channels"]}


SYSTEM = """당신은 음악 스트리밍 서비스 KKBOX의 CRM 카피라이터입니다. 이탈 위험 회원 그룹에 보낼 리텐션 메시지를 한국어로 작성합니다.
규칙:
- 허용된 혜택 범위만 언급합니다. 허용 혜택이 '없음'이면 할인·무료·쿠폰 등 어떤 혜택도 언급하지 않습니다.
- 그룹 통계만 주어지므로 개인 이름·이용 기록 등 개인화 표현을 만들지 않습니다.
- 과장·압박 표현(마지막 기회, 무조건, 지금 안 하면 등)을 쓰지 않습니다.
- 앱 푸시: 제목 25자 이내, 본문 60자 이내. 카카오 알림톡 · 문자(SMS/LMS): 본문 90자 이내. 이메일: 제목 40자 이내, 본문 3문단 이내, 마지막에 해지 방법 안내 1문장.
- 출력은 JSON 하나만: {"채널명": {"제목": "...", "본문": "..."}} (요청된 채널만)."""


def _claude(ctx, seed):
    import anthropic# type: ignore  # 선택 패키지
    facts = "\n".join(f"- {f}" for f in ctx["facts"])
    prompt = (f"대상: {ctx['tier']} 회원 {ctx['n']:,}명\n주요 이탈 요인(모델 예측 기여 1순위): {ctx['cause_name']}\n"
              f"권장 대응 전략: {ctx['action']}\n그룹 이용 특성 (유지 회원 평균 대비):\n{facts}\n"
              f"채널: {', '.join(ctx['channels'])}\n톤: {TONE[ctx['tone']]}\n허용 혜택: {BENEFIT[ctx['benefit']] or '없음'}\n"
              f"변형 번호: {seed} (이전과 다른 표현으로)")
    client = anthropic.Anthropic()
    r = client.messages.create(model=MODEL, max_tokens=4000, system=SYSTEM, messages=[{"role": "user", "content": prompt}],
                               extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
                               extra_body={"fallbacks": "default", "output_config": {"effort": "low"}})
    if r.stop_reason == "refusal":
        raise RuntimeError("모델이 요청을 거절함")
    text = "".join(b.text for b in r.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    out = json.loads(m.group(0)) if m else {}
    return {k: {"제목": str(out[k].get("제목", "")), "본문": str(out[k].get("본문", ""))} for k in ctx["channels"] if k in out}


def generate(ctx, seed=0):
    """→ (채널별 메시지, 생성 방식 문구)"""
    try:
        msg = _claude(ctx, seed)
        if len(msg) == len(ctx["channels"]):
            return msg, f"AI 생성 · {MODEL}"
        why = "응답 형식 오류"
    except ImportError:
        why = "anthropic 패키지 미설치"
    except Exception as e:  # 인증 없음·네트워크·거절 등
        why = type(e).__name__
    return _rule(ctx, seed), f"규칙 기반 생성 (AI 미연결: {why})"


def check(texts, ben):
    """발송 전 점검 → [(항목, True 통과 / False 수정 필요 / None 담당자 확인)]"""
    t = " ".join(texts)
    ok = BENEFIT[ben]
    over = any(w in t for w in ["할인", "무료", "쿠폰", "혜택가"]) if not ok else any(w in t and w not in ok for w in OVER)
    pii = bool(re.search(r"[A-Za-z0-9+/]{20,}={0,2}|\d{3}-\d{3,4}-\d{4}|@\w+\.", t))
    return [("허용 혜택 범위 준수", not over), ("과장·압박 표현 없음", not any(w in t for w in BANNED)),
            ("개인정보·회원 ID 미포함", not pii), ("담당자 최종 검토", None)]


STATUS = "발송 요청 등록 (CRM 미연동 · 실제 전송 없음)"


def _path():
    return C.RESULTS / "send_log.json"


def load():
    f = _path()
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def send(rec):
    """발송 확정 → 발송 기록에 추가 (CRM 연동 시 이 함수에서 실제 발송 API 호출)"""
    rows = load() + [{"발송 시각": datetime.now().strftime("%Y-%m-%d %H:%M"), **rec, "상태": STATUS}]
    _path().write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(rows)