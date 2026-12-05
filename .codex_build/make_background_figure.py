from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager

out = Path(r"D:\Coding\大论文\选题背景_天气航线示意图.png")
# Prefer a Windows Chinese font for editable-looking labels in the image.
font_candidates = ["Microsoft YaHei", "SimHei", "DengXian", "Arial"]
font_name = "DejaVu Sans"
for candidate in font_candidates:
    try:
        path = font_manager.findfont(candidate, fallback_to_default=False)
        if path and Path(path).exists():
            font_name = candidate
            break
    except Exception:
        pass
plt.rcParams["font.family"] = font_name
plt.rcParams["axes.unicode_minus"] = False

rng = np.random.default_rng(7)
x = np.linspace(0, 100, 240)
y = np.linspace(0, 60, 150)
X, Y = np.meshgrid(x, y)
# Smooth synthetic weather-risk field for an explanatory schematic.
def blob(cx, cy, sx, sy, amp):
    return amp * np.exp(-(((X-cx)/sx)**2 + ((Y-cy)/sy)**2)/2)
risk = (
    0.14
    + blob(42, 39, 14, 10, 0.68)
    + blob(61, 22, 12, 9, 0.58)
    + blob(78, 43, 16, 11, 0.34)
    + 0.05*np.sin(X/8) * np.cos(Y/7)
)
risk = np.clip(risk, 0, 1)

cmap = LinearSegmentedColormap.from_list(
    "weather", ["#edf7fb", "#b6dce9", "#72b9cf", "#f2c66d", "#d95d5d"]
)
fig, ax = plt.subplots(figsize=(12, 6.6), dpi=180)
fig.patch.set_facecolor("white")
ax.set_facecolor("#eef7fa")
im = ax.imshow(risk, origin="lower", extent=[0,100,0,60], cmap=cmap, vmin=0, vmax=1, alpha=0.95, aspect="auto")
# subtle grid to read the spatial layout
for xx in np.arange(0, 101, 10):
    ax.plot([xx, xx], [0, 60], color="white", lw=0.45, alpha=0.35, zorder=1)
for yy in np.arange(0, 61, 10):
    ax.plot([0, 100], [yy, yy], color="white", lw=0.45, alpha=0.35, zorder=1)

# Two candidate routes: a global-shortest route and a weather-aware route.
route_global = np.array([[10,10],[28,19],[45,33],[62,39],[82,49],[94,52]])
route_decision = np.array([[10,10],[25,12],[39,16],[53,14],[67,24],[81,38],[94,52]])
ax.plot(route_global[:,0], route_global[:,1], color="#6c757d", lw=2.4, ls="--", label="Global shortest route", zorder=4)
ax.plot(route_decision[:,0], route_decision[:,1], color="#043b73", lw=4.0, label="Weather-aware route", zorder=5)
# Start and target markers
ax.scatter([10,94],[10,52], s=170, c=["#0b7a75","#a62c3b"], edgecolors="white", linewidths=2, zorder=7)
ax.text(10, 6.2, "起点", ha="center", va="top", fontsize=12, color="#12324a", weight="bold", zorder=8)
ax.text(94, 55.5, "目标", ha="center", va="bottom", fontsize=12, color="#12324a", weight="bold", zorder=8)

# Speed-adjustment arrows and labels along the selected route.
segments = [(25,12,39,16,"v↑"),(39,16,53,14,"v≈"),(53,14,67,24,"v↓"),(67,24,81,38,"v↓"),(81,38,94,52,"v↑")]
for x1,y1,x2,y2,label in segments:
    t=0.55
    px=x1+(x2-x1)*t; py=y1+(y2-y1)*t
    dx=(x2-x1)*0.13; dy=(y2-y1)*0.13
    ax.add_patch(FancyArrowPatch((px-dx,py-dy),(px+dx,py+dy), arrowstyle="-|>", mutation_scale=14, lw=1.7, color="#043b73", zorder=6))
    ax.text(px, py+3.3, label, ha="center", va="center", fontsize=11, color="#043b73", weight="bold", zorder=8,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#6d8eaa", lw=0.8, alpha=0.9))

# Highlight the decision-relevant corridor.
ax.add_patch(Circle((57,20), 10, fill=False, ec="#fff7e6", lw=2.0, ls=":", zorder=3))
ax.text(57, 7, "关键决策航段", ha="center", va="center", fontsize=11, color="#704c00",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff7e6", ec="#d4a13a", lw=0.8, alpha=0.95), zorder=8)

# Compact legend and colorbar.
leg = ax.legend(loc="upper left", frameon=True, framealpha=0.93, facecolor="white", edgecolor="#c6d4dd", fontsize=10)
leg.get_frame().set_linewidth(0.8)
cb = fig.colorbar(im, ax=ax, fraction=0.027, pad=0.02)
cb.set_ticks([0.15,0.55,0.9])
cb.set_ticklabels(["低", "中", "高"])
cb.ax.tick_params(labelsize=9, colors="#345")
cb.outline.set_edgecolor("#a8bcc9")
cb.set_label("天气风险强度", fontsize=10, color="#345")

ax.set_xlim(0,100); ax.set_ylim(0,60)
ax.set_xlabel("航行方向 / 空间位置", fontsize=10, color="#345")
ax.set_ylabel("天气场变化方向", fontsize=10, color="#345")
ax.tick_params(labelsize=9, colors="#527080")
for spine in ax.spines.values():
    spine.set_color("#9ab7c4")
    spine.set_linewidth(0.8)
ax.set_title("动态天气场下的航线—航速协同决策示意", fontsize=17, color="#063f60", weight="bold", pad=12)
fig.text(0.5, 0.015, "概念示意图：天气风险为可控场景示意，不对应具体航次观测值", ha="center", fontsize=9, color="#6a7f89")
fig.tight_layout(rect=[0,0.04,1,1])
fig.savefig(out, bbox_inches="tight", facecolor="white")
print(out)
