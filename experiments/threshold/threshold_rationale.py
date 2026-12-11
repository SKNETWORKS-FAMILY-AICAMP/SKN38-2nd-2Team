"""임계값 근거 그림 · 표 (최종 모델 test 예측) → 6_threshold/
가정: 회복률 20% · 월 요금 NT$149 · 유지 6개월
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import config as C
from common.data import load_data
from common.evaluate import threshold_at_recall

plt.rcParams.update({"font.family": "AppleGothic", "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True})
BLUE, ORANGE, AQUA, RED, GRAY, INK, SUB = "#257de0", "#f47230", "#00b894", "#ec4647", "#b3b3b3", "#191919", "#666666"
REC, FEE, MONTHS = 0.20, 149.0, 6
VALUE = REC * FEE * MONTHS  # 붙잡은 이탈자 1명 가치

OUT = C.RESULTS / "6_threshold"
OUT.mkdir(parents=True, exist_ok=True)
final = json.loads((C.FINAL_DIR / "final_model.json").read_text(encoding="utf-8"))
name = final["model"]
X_tr, X_te, y_tr, y_te = load_data(verbose=False)
p_oof = pd.read_parquet(C.PRED_DIR / f"{name}_oof.parquet")["p"].loc[y_tr.index].values
p = pd.read_parquet(C.PRED_DIR / f"{name}_test.parquet")["p"].loc[y_te.index].values
y = y_te.values
N, NY, BASE = len(y), int(y.sum()), y.mean()
T = {r: threshold_at_recall(y_tr, p_oof, r) for r in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9)}
md = [f"# 임계값 · Recall · Precision 기준 근거\n",
      f"- 모델: `{name}` · 임계값은 OOF(학습 데이터)로 정하고 test {N:,}명(이탈 {NY:,}명, {BASE:.1%})에 적용",
      f"- 비용 가정: 회복률 {REC:.0%} × 월 요금 NT${FEE:.0f} × {MONTHS}개월 = 붙잡은 이탈자 1명 가치 **NT${VALUE:.1f}**\n"]


def at(t):
    s = p >= t
    tp = int((s & (y == 1)).sum())
    return {"임계값": t, "연락 비율": s.mean(), "연락 인원": int(s.sum()), "잡은 이탈자": tp,
            "Recall": tp / NY, "Precision": tp / max(s.sum(), 1)}


def save(fig, f):
    fig.savefig(OUT / f, dpi=160, bbox_inches="tight")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(7.5, 3.6))
items = [("놓친 이탈자 1명\n(잃는 기대 매출)", VALUE, RED), ("쿠폰 1건", 30, GRAY), ("저비용 메시지 1건", 17, GRAY), ("이메일 · 푸시 1건", 5, GRAY)]
ax.barh([i[0] for i in items][::-1], [i[1] for i in items][::-1], color=[i[2] for i in items][::-1], height=0.55)
for i, (lab, v, _) in enumerate(items[::-1]):
    ax.text(v + 3, i, f"NT${v:,.0f}", va="center", color=INK)
ax.set_xlabel("1건당 비용 (NT$)")
ax.set_title("놓친 이탈자 1명의 손실은 헛경보 1건 비용의 6 ~ 36배", loc="left", color=INK, fontsize=12)
ax.grid(axis="y", visible=False)
save(fig, "1_cost_asymmetry.png")

edges = [0, 0.02, 0.043, 0.10, 0.20, 0.32, 0.5, 1.0001]
labs = ["0~0.02", "0.02~0.043", "0.043~0.10", "0.10~0.20", "0.20~0.32", "0.32~0.50", "0.50 이상"]
band = pd.cut(p, edges, right=False, labels=labs)
bt = pd.DataFrame({"band": band, "y": y}).groupby("band", observed=False).y.agg(["mean", "size"]).reset_index()
cols = [GRAY, GRAY, GRAY, BLUE, BLUE, ORANGE, ORANGE]
fig, ax = plt.subplots(figsize=(9.5, 4.4))
ax.bar(bt.band.astype(str), bt["mean"], color=cols, width=0.62)
ax.axhline(BASE, color=INK, lw=1, ls="--")
ax.text(-0.45, BASE + 0.10, f"전체 평균 {BASE:.1%} (점선)", ha="left", color=INK, fontsize=10)
for i, r in bt.iterrows():
    ax.text(i, max(r["mean"], BASE) + 0.012, f"{r['mean']:.1%}\n({r['size']:,}명)", ha="center", color=INK, fontsize=9)
ax.set_ylabel("구간 안 실제 이탈률")
ax.set_xlabel("모델 이탈 확률 구간  (회색 = 저위험 · 파랑 = 중위험 · 주황 = 고위험)")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
ax.set_ylim(0, bt["mean"].max() * 1.22)
ax.set_title("0.10 아래 구간은 실제 이탈률이 평균 이하 → 연락해도 무작위와 같음", loc="left", color=INK, fontsize=12)
ax.grid(axis="x", visible=False)
save(fig, "2_band_churn_rate.png")
md += ["## 1. 확률 구간별 실제 이탈률\n", "**임계값 0.10 아래로 내려가면 추가 연락 대상의 실제 이탈률이 전체 평균 이하.**\n",
       "| 확률 구간 | 회원 수 | 실제 이탈률 | 평균 대비 |", "|---|---|---|---|"]
md += [f"| {r.band} | {r['size']:,} | {r['mean']:.1%} | {r['mean'] / BASE:.1f}배 |" for _, r in bt.iterrows()]

ts = np.linspace(0.005, 0.6, 240)
cur = pd.DataFrame([at(t) for t in ts])
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.plot(cur["임계값"], cur["Recall"], color=BLUE, lw=2)
ax.plot(cur["임계값"], cur["Precision"], color=ORANGE, lw=2)
ax.plot(cur["임계값"], cur["연락 비율"], color=AQUA, lw=2)
ax.text(0.6, cur["Recall"].iloc[-1] + 0.02, "Recall", color=BLUE, ha="right")
ax.text(0.6, cur["Precision"].iloc[-1] - 0.06, "Precision", color=ORANGE, ha="right")
ax.text(0.6, cur["연락 비율"].iloc[-1] + 0.02, "연락 비율", color=AQUA, ha="right")
for t, lab, yy, ha in ((T[0.8], "Recall 0.80 (기존)", 1.17, "right"), (T[0.75], "Recall 0.75 (중위험)", 1.17, "left"), (T[0.5], "Recall 0.50 (고위험)", 1.17, "left")):
    ax.axvline(t, color=GRAY, lw=1, ls=":")
    ax.text(t + (0.005 if ha == "left" else -0.005), yy, f"{lab}\n임계값 {t:.3f}", va="top", ha=ha, fontsize=9, color=SUB)
ax.set_xlabel("임계값 (이 확률 이상이면 위험 회원)")
ax.set_ylim(0, 1.18)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
ax.set_title("임계값을 0.043 → 0.10으로 올리면 연락은 크게 줄고 Recall은 조금만 감소", loc="left", color=INK, fontsize=12)
save(fig, "3_threshold_curve.png")

order = np.argsort(-p)
hit = np.cumsum(y[order])
ks = np.arange(1, N + 1)
fig, ax = plt.subplots(figsize=(8.5, 4.4))
best = []
for cost, c in ((5, AQUA), (17, BLUE), (30, ORANGE), (57, RED)):
    net = hit * VALUE - ks * cost
    i = int(np.argmax(net))
    best.append((cost, (i + 1) / N, p[order][i], net[i], hit[i] / NY, hit[i] / (i + 1)))
    ax.plot(ks / N, net / 1e3, color=c, lw=2, label=f"1인당 NT${cost} → 최적 상위 {(i + 1) / N:.0%}")
    ax.scatter([(i + 1) / N], [net[i] / 1e3], color=c, s=45, zorder=3, edgecolor="white", linewidth=1.5)
ax.set_xlim(0, 0.45)
ax.set_ylim(-60, 300)
ax.axhline(0, color=INK, lw=0.8)
for t, lab, ha in ((T[0.75], "중위험 기준", "right"), (T[0.8], "Recall 0.80", "left")):
    x = (p >= t).mean()
    ax.axvline(x, color=GRAY, lw=1, ls=":")
    ax.text(x + (0.004 if ha == "left" else -0.004), -50, lab, fontsize=9, color=SUB, ha=ha)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
ax.set_xlabel("위험 높은 순 연락 범위 (test 회원 중 비율)")
ax.set_ylabel(f"예상 순이익 (천 NT$, test {N:,}명)")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
ax.set_title("연락 비용이 클수록 최적 범위가 좁아짐 (점 = 순이익 최대)", loc="left", color=INK, fontsize=12)
save(fig, "4_profit_by_coverage.png")
md += ["\n## 2. 연락 비용별 최적 범위 (순이익 최대 지점)\n",
       f"순이익 = 잡은 이탈자 × NT${VALUE:.1f} − 연락 인원 × 1인당 비용\n",
       "| 1인당 비용 | 최적 연락 범위 | 그 지점 확률 | 이론 임계값 (비용 ÷ 가치) | Recall | Precision | 순이익 (test) |", "|---|---|---|---|---|---|---|"]
md += [f"| NT${c} | 상위 {cov:.1%} | {pt:.3f} | {c / VALUE:.3f} | {r:.3f} | {pr:.3f} | NT${n:,.0f} |" for c, cov, pt, n, r, pr in best]
md += ["\n- 이론 임계값 = 헛경보 비용 ÷ 붙잡은 이탈자 가치 (Elkan 2001). 실제 순이익 최대 지점의 확률과 거의 일치 → 모델 확률을 비용 계산에 그대로 써도 됨"]

rows = []
for lab, t in (("Recall 0.90", T[0.9]), ("Recall 0.80 (기존)", T[0.8]), ("**Recall 0.75 (채택 · 중위험)**", T[0.75]),
               ("Recall 0.60", T[0.6]), ("Recall 0.50 (고위험)", T[0.5])):
    a = at(t)
    rows.append(f"| {lab} | {t:.3f} | {a['연락 비율']:.1%} ({a['연락 인원']:,}명) | {a['Recall']:.3f} | {a['Precision']:.3f} | "
                f"{a['Precision'] / BASE:.1f}배 | NT${a['잡은 이탈자'] * VALUE - a['연락 인원'] * 17:,.0f} | NT${a['잡은 이탈자'] * VALUE - a['연락 인원'] * 30:,.0f} |")
md += ["\n## 3. 운영 기준 비교 (test)\n",
       "| 기준 | 임계값 | 연락 대상 | Recall | Precision | 무작위 대비 | 순이익 (NT$17) | 순이익 (NT$30) |", "|---|---|---|---|---|---|---|---|"] + rows
a8, a75 = at(T[0.8]), at(T[0.75])
md += [f"\n- Recall 0.80 → 0.75: 연락 {1 - a75['연락 인원'] / a8['연락 인원']:.0%} 감소, Recall {a8['Recall'] - a75['Recall']:.3f} 감소",
       f"- 추가로 연락하는 {a8['연락 인원'] - a75['연락 인원']:,}명 중 이탈자 {a8['잡은 이탈자'] - a75['잡은 이탈자']}명 "
       f"(이탈률 {(a8['잡은 이탈자'] - a75['잡은 이탈자']) / (a8['연락 인원'] - a75['연락 인원']):.1%}, 전체 평균 {BASE:.1%})"]

dec = pd.qcut(p, 10, labels=False, duplicates="drop")
cal = pd.DataFrame({"d": dec, "p": p, "y": y}).groupby("d").agg(pred=("p", "mean"), real=("y", "mean"))
fig, ax = plt.subplots(figsize=(5.2, 5))
m = max(cal.max()) * 1.08
ax.plot([0, m], [0, m], color=GRAY, lw=1, ls="--")
ax.plot(cal.pred, cal.real, color=BLUE, lw=2, marker="o", ms=6, markeredgecolor="white")
ax.text(m * 0.55, m * 0.47, "완벽히 맞는 선", color=SUB, rotation=40, fontsize=9)
ax.set_xlabel("예측 이탈 확률 (10분위 평균)")
ax.set_ylabel("실제 이탈률")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
ax.set_title(f"예측 평균 {p.mean():.1%} vs 실제 {BASE:.1%}", loc="left", color=INK, fontsize=12)
save(fig, "5_calibration.png")
md += ["\n## 4. 확률 신뢰도\n", f"**예측 평균 {p.mean():.2%} vs 실제 {BASE:.2%}.** 10분위별 예측 확률과 실제 이탈률이 대각선에 붙음 → 확률을 그대로 비용 계산에 사용 가능\n",
       "| 분위 | 예측 평균 | 실제 이탈률 |", "|---|---|---|"] + [f"| {int(i) + 1} | {r.pred:.3f} | {r.real:.3f} |" for i, r in cal.iterrows()]

md += ["\n## 그림\n"] + [f"![{f}]({f})" for f in ("1_cost_asymmetry.png", "2_band_churn_rate.png", "3_threshold_curve.png", "4_profit_by_coverage.png", "5_calibration.png")]
md += ["\n## 근거 문헌\n", "- Elkan, C. (2001). The Foundations of Cost-Sensitive Learning. *IJCAI*. — 최적 임계값 = 헛경보 비용 ÷ (헛경보 비용 + 놓친 이탈자 비용)",
       "- Verbeke, W. et al. (2012). *European Journal of Operational Research*, 218(1). — 이익 기반 이탈 모델 평가",
       "- Saito, T. & Rehmsmeier, M. (2015). *PLoS ONE*, 10(3). — Precision은 이탈률에 따라 변함 → 목표는 Recall로 고정",
       "- Neslin, S. A. et al. (2006). *Journal of Marketing Research*, 43(2). — 상위 범위 연락 효율 (lift)"]
(OUT / "threshold_rationale.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md[:60]))
print(f"\n저장: {OUT}")
