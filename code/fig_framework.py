"""Figure 1: the four-layer multimodal framework (schematic)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import PAL, INK, INK2, savefig

fig, ax = plt.subplots(figsize=(11, 6.4))
ax.set_xlim(0, 110); ax.set_ylim(0, 64); ax.axis("off")


def box(x, y, w, h, title, body, edge, fill="#ffffff", tsize=9.5, bsize=7.6, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                lw=1.4, ec=edge, fc=fill))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=tsize, color=INK,
            fontweight="bold" if bold else "normal")
    ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=bsize, color=INK2, linespacing=1.35)


def arrow(x0, y0, x1, y1, color=INK2, style="-|>", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11, lw=lw,
                                 color=color, linestyle=ls, shrinkA=0, shrinkB=0))


# ---------------- data modalities (left column)
ax.text(10.5, 62.2, "Data modalities", ha="center", fontsize=10, fontweight="bold", color=INK)
mods = [("M1 Operational records", "DataCo orders, USAID shipments"),
        ("M2 Macro, freight, prices", "FRED, Cass, Pink Sheet"),
        ("M3 Uncertainty, geopolitics", "EPU, GPR indices"),
        ("M4 Maritime AIS", "PortWatch chokepoints, ports"),
        ("M5 News media", "GDELT tone and volume"),
        ("M6 Disasters", "EM-DAT events")]
for k, (t, b) in enumerate(mods):
    y = 52.5 - k * 9.6
    ax.add_patch(FancyBboxPatch((0.6, y), 19.8, 7.2, boxstyle="round,pad=0.2,rounding_size=1", lw=1, ec="#bdbdbd", fc="#f6f6f6"))
    ax.text(10.5, y + 4.9, t, ha="center", fontsize=7.1, color=INK, fontweight="bold")
    arrow(20.7, y + 3.6, 22.6, y + 3.6, color="#b0b0b0", style="-", lw=0.9)
    ax.text(10.5, y + 2.0, b, ha="center", fontsize=7.0, color=INK2)

# ---------------- protocol band (bottom)
ax.add_patch(FancyBboxPatch((25, 0.6), 84, 5.2, boxstyle="round,pad=0.2,rounding_size=1", lw=1, ec="#bdbdbd", fc="#fbfbfb"))
ax.text(67, 3.2, "Evaluation protocol: ex-ante features and leakage controls  |  rolling-origin validation  |  naive and strong baselines  |"
        "\nDiebold-Mariano (HLN), McNemar and bootstrap tests with Holm correction  |  calibration (ECE)  |  TreeSHAP explanations",
        ha="center", va="center", fontsize=7.2, color=INK2, linespacing=1.4)

# ---------------- layers
L = [  # x, y, w, h, title, body, colour
    (26, 36, 38, 23.5, "Layer 1  Disruption detection",
     "MM-RiskNet: stacked LightGBM + XGBoost + logistic\nwith logit meta-learner and isotonic calibration\n\n"
     "Output: calibrated late-delivery probability\n$p_i = \\Pr(Y_i = 1 \\mid \\mathbf{x}_i)$\n\nEvidence: DataCo (180k lines), USAID SCMS (10k)\nModalities: M1, M2", PAL[0]),
    (70, 36, 38.5, 23.5, "Layer 2  Systemic risk intelligence",
     "MEF: discounted inverse-MSE fusion of modality\nexperts forecasting the GSCPI at h = 1-12 months\n\n"
     "MM-EWS: multimodal early warning of chokepoint\ndisruption onsets within four weeks\n\nEvidence: 1998-2026 monthly panel; 25 chokepoints\nModalities: M2, M3, M4, M5, M6", PAL[1]),
    (26, 8.5, 38, 23.5, "Layer 4  Resource optimisation",
     "Delivery promising: newsvendor quantile of the\npredicted shipping-time distribution\n\n"
     "Expediting: weekly 0-1 knapsack under budget,\nvalued against random, rule-based and oracle policies\n\nOutput: cost reduction, value of information\nInputs: M1 and Layer 1 probabilities", PAL[2]),
    (70, 8.5, 38.5, 23.5, "Layer 3  Resilience analytics",
     "Resilience triangle: depth, time to recovery,\nloss area and resilience index $\\mathcal{R}$\n\n"
     "Interrupted time series of chokepoint shocks;\nMarkov-switching pressure regimes; local projections\nto prices, output and inventories\n\nModalities: M2, M3, M4"
     , PAL[6]),
]
for x, y, w, h, t, b, c in L:
    box(x, y, w, h, t, b, c)

# data bus -> layers (each layer box lists the modalities it uses)
ax.plot([22.6, 22.6], [8.2, 56.1], color="#b0b0b0", lw=0.9)
arrow(22.6, 47.8, 25.4, 47.8, color="#b0b0b0", lw=0.9)
arrow(22.6, 20.3, 25.4, 20.3, color="#b0b0b0", lw=0.9)
# layer flow: 1 -> 2 (risk signals), 2 -> 3 (regimes / shocks), 3 -> 4 (stress scenarios), 1 -> 4 (probabilities)
arrow(89.2, 35.6, 89.2, 32.4, color=INK2)
ax.text(90.2, 34.0, "regimes, onsets", ha="left", fontsize=6.6, color=INK2)
arrow(69.6, 20.3, 64.4, 20.3, color=INK2)
ax.text(67, 22.6, "shock profiles", ha="center", fontsize=6.6, color=INK2)
arrow(45, 35.6, 45, 32.4, color=INK2)
ax.text(46, 34.0, "calibrated $p_i$", ha="left", fontsize=6.6, color=INK2)

ax.set_title("Multimodal framework for predictive supply chain risk intelligence and resource optimisation",
             fontsize=11, color=INK, pad=4)
savefig(fig, "fig01_framework")
