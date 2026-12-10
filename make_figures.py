"""Submission figures for the second-day paper (aggregate numbers only).
Outputs PDF (vector), TIFF (600 dpi, LZW) and PNG (600 dpi) to ./figures/."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
BLUE, GREY, GRID, INK, INK2 = "#2F6FD6", "#A9A9A1", "#E6E6E3", "#1F1F1F", "#5C5C5C"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7})
W = 7.48  # 190 mm, full page width


def save(fig, name):
    for ext, kw in [("pdf", {}), ("png", {"dpi": 600}),
                    ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


# ---------------- Figure 1: design
fig, ax = plt.subplots(figsize=(W, 2.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
cx = lambda d: 30 + (d - 1) * 17.5
cw, ch = 15.5, 6.5
for d in range(1, 5):
    ax.text(cx(d) + cw / 2, 37, f"Day {d}", ha="center", va="center", fontweight="bold", color=INK)
for i, (arm, note, used) in enumerate([("One day", "what a single record shows", 1),
                                       ("Two days", "what a second record adds", 2)]):
    y = 26 - i * 10
    ax.text(0, y + 4.3, arm, fontweight="bold", color=INK, va="center")
    ax.text(0, y + 1.6, note, color=INK2, va="center")
    for d in range(1, 5):
        if d <= used:
            fc, ec, ls, lab, tc, fw = "#DCE7F9", BLUE, "-", "Assessed", BLUE, "bold"
        elif d <= 2:
            fc, ec, ls, lab, tc, fw = "white", GREY, "--", "Not used", INK2, "normal"
        else:
            fc, ec, ls, lab, tc, fw = "#E3E3DE", "#E3E3DE", "-", "Reference", INK, "normal"
        ax.add_patch(FancyBboxPatch((cx(d), y), cw, ch, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=fc, ec=ec, ls=ls, lw=1))
        ax.text(cx(d) + cw / 2, y + ch / 2, lab, ha="center", va="center", color=tc, fontweight=fw)
ax.plot([cx(1), cx(2) + cw - 1.2], [7, 7], color=BLUE, lw=1.6)
ax.plot([cx(3) + 1.2, cx(4) + cw], [7, 7], color=GREY, lw=1.6)
ax.text((cx(2) + cw + cx(3)) / 2, 7, "vs", ha="center", va="center", fontweight="bold", color=INK)
ax.text(cx(1) + cw + 1, 3.5, "Top priority from the assessed days", ha="center", va="center", color=INK)
ax.text(cx(3) + cw + 1, 3.5, "Top priority from days 3 and 4", ha="center", va="center", color=INK)
save(fig, "Figure1_design")

# ---------------- Figure 2: agreement by number of days
sim = {"Online recalls": [45.6, 56.6, 62.8, 66.8], "Food diaries": [52.5, 63.4, 69.3, 73.1]}
obs = {"Online recalls": [41.4, 45.5], "Food diaries": [47.8, 54.4]}
col = {"Online recalls": GREY, "Food diaries": BLUE}
fig, ax = plt.subplots(figsize=(W * 0.75, 3.4))
days = [1, 2, 3, 4]
for k in sim:
    ax.plot(days, sim[k], "-o", color=col[k], lw=2, ms=5, zorder=3)
    ax.plot([1, 2], obs[k], "--o", color=col[k], lw=1.2, ms=5, mfc="white", mew=1.6, zorder=3)
    ax.text(4.08, sim[k][-1], k, va="center", color=BLUE if k == "Food diaries" else INK2)
g_d, g_r = sim["Food diaries"][1] - sim["Food diaries"][0], sim["Online recalls"][1] - sim["Online recalls"][0]
ax.text(1.95, sim["Food diaries"][1] + 1.6, f"+{g_d:.1f}", ha="right", color=BLUE, fontweight="bold")
ax.text(2.12, 59.6, f"+{g_r:.1f}", ha="left", color=INK2, fontweight="bold")
ax.set_xticks(days, ["1 day", "2 days", "3 days", "4 days"])
ax.set_ylim(30, 80); ax.set_xlim(0.8, 4.9)
ax.set_ylabel("Top priority matches usual intake (%)")
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.plot([], [], "-o", color=INK2, label="Simulation, compared with known usual intake")
ax.plot([], [], "--o", color=INK2, mfc="white", label="Observed, compared with days 3 and 4")
ax.legend(frameon=False, loc="lower right", fontsize=7.5)
save(fig, "Figure2_days")

# ---------------- Figure 3: forest plot
rows = [("Main analysis (pre-specified)", 4.1, 1.2, 6.9, 6.6, 5.4, 7.9),
        ("Recommended scoring rule", 6.7, 4.0, 8.8, 7.2, 5.9, 8.5),
        ("Public health first ranking", 3.0, 0.8, 5.2, 4.0, 3.1, 5.1),
        ("Clinical safety first ranking", 4.4, 2.1, 6.7, 6.0, 4.7, 7.5),
        ("Red meat limit of 90 g", 4.3, None, None, 6.5, None, None),
        ("All 6 pairs of days", 5.3, None, None, 6.1, None, None),
        ("Typical days only", 8.9, None, None, 6.3, None, None),
        ("On blood pressure medication", 9.6, None, None, 7.0, None, None)]
fig, ax = plt.subplots(figsize=(W, 3.6))
for i, (lab, r, rl, rh, d, dl, dh) in enumerate(rows):
    y = len(rows) - 1 - i
    for v, lo, hi, c, off in [(r, rl, rh, GREY, 0.14), (d, dl, dh, BLUE, -0.14)]:
        if lo is not None:
            ax.plot([lo, hi], [y + off] * 2, color=c, lw=1.6)
        ax.plot(v, y + off, "o", color=c, ms=5)
ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlim(-0.3, 10.5); ax.set_xticks(range(0, 11, 2))
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("Gain from adding day 2 (percentage points)")
ax.tick_params(axis="y", length=0)
ax.plot([], [], "o", color=GREY, label="Online recalls"); ax.plot([], [], "o", color=BLUE, label="Food diaries")
ax.legend(frameon=False, loc="upper right", fontsize=7.5)
save(fig, "FigureS1_forest")

# ---------------- Figure 4: confidence rule
data = {"Online recalls": dict(share=[0, .186, .294, .443, .556, 1], acc=[39.0, 41.48, 43.3, 43.89, 43.49, 43.0], d=2),
        "Food diaries": dict(share=[0, .194, .308, .449, .556, 1], acc=[42.62, 45.91, 47.3, 48.82, 49.26, 48.06], d=2)}
fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True)
for ax, (k, v) in zip(axes, data.items()):
    s, a = [x * 100 for x in v["share"]], v["acc"]
    ax.plot([0, 100], [a[0], a[-1]], "--", color=GREY, lw=1.4)
    ax.plot(s, a, "-", color=BLUE, lw=2)
    ax.plot(s[1:-1], a[1:-1], "o", color=BLUE, ms=4)
    ax.plot(s[2], a[2], "o", color=BLUE, ms=8)
    ax.plot([0, 100], [a[0], a[-1]], "o", color=GREY, ms=5)
    ax.annotate(f"{s[2]:.0f}% asked: {a[2]:.1f}", (s[2], a[2]), xytext=(-8, 6) if k == "Food diaries" else (0, 16), textcoords="offset points",
                color=BLUE, fontweight="bold", fontsize=7.5, ha="right" if k == "Food diaries" else "center")
    ax.text(0.98, 0.05, f"Asking nobody: {a[0]:.1f}   Asking everyone: {a[-1]:.1f}", transform=ax.transAxes,
            ha="right", color=INK2, fontsize=7.5)
    ax.set_title(k, loc="left", fontweight="bold", fontsize=9, color=INK)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("Share asked for a second day")
axes[0].set_ylabel("Agreement with reference (%)")
axes[0].set_ylim(38, 50.5)
axes[1].plot([], [], "-", color=BLUE, lw=2, label="Confidence rule")
axes[1].plot([], [], "--", color=GREY, lw=1.4, label="Random asking")
for ax, pv in zip(axes, [42.2, 47.2]):
    ax.axhline(pv, color="#7A7A74", lw=1.1, ls=(0, (1, 2.5)))
axes[1].plot([], [], color="#7A7A74", lw=1.1, ls=(0, (1, 2.5)), label="Population default")
fig.legend(frameon=False, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.13))
save(fig, "Figure4_rule")

# ---------------- Figure 3: trade-off
T = {"Online recalls": [("Default", "pop", 16.7, 72.6), ("Day 1", "raw", 32.0, 81.2), ("Days 1 and 2", "raw", 34.2, 84.2),
                        ("Shrinkage, 1 day", "shr", 26.6, 87.7), ("Shrinkage, 2 days", "shr", 29.2, 91.1)],
     "Food diaries": [("Default", "pop", 14.3, 79.7), ("Day 1", "raw", 28.1, 79.2), ("Days 1 and 2", "raw", 31.8, 83.5),
                      ("Shrinkage, 1 day", "shr", 21.7, 86.9), ("Shrinkage, 2 days", "shr", 26.8, 90.1)]}
fig, axes = plt.subplots(1, 2, figsize=(W, 3.2), sharey=True)
DARK = "#4A4A46"
for ax, (k, pts) in zip(axes, T.items()):
    d = {p[0]: p for p in pts}
    for a, b, c in [("Day 1", "Days 1 and 2", DARK), ("Shrinkage, 1 day", "Shrinkage, 2 days", BLUE)]:
        ax.plot([d[a][2], d[b][2]], [d[a][3], d[b][3]], color=c, lw=1.2, alpha=0.6)
    for name, fam, x, y in pts:
        c = BLUE if fam == "shr" else DARK
        ax.plot(x, y, "o", ms=6, color=c, mfc="white" if fam == "pop" else c, mew=1.6)
        ha, dx = ("right", -6) if fam == "shr" else ("left", 6)
        dy = -11 if name == "Day 1" else -3
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, color=c, fontsize=7.5)
    ax.set_title(k, loc="left", fontweight="bold", fontsize=9, color=INK)
    ax.set_xlim(10, 40); ax.set_ylim(70, 95)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("Balanced agreement (%)")
axes[0].set_ylabel("Goal is a problem on reference days (%)")
save(fig, "Figure3_tradeoff")
print(sorted(os.listdir(OUT)))
