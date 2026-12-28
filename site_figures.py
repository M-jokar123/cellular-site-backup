"""Render timing decisions and observed outage inputs from archived tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
evidence = root / "outputs/reference"
blue, orange, teal, gray = "#28668d", "#a65d20", "#18796b", "#525f6b"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


(root / "generated").mkdir(exist_ok=True)


def canvas():
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.75))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.86, bottom=0.28, wspace=0.49)
    for ax in axes:
        ax.grid(axis="y", alpha=0.17)
    return fig, axes


def finish(fig, axes, labels, filename):
    for ax, label in zip(axes, labels):
        ax.text(
            0.5,
            -0.35,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            weight="bold",
            fontsize=8.5,
        )
    fig.savefig(root / "generated" / filename, metadata={"CreationDate": None})
    plt.close(fig)


curves = pd.read_csv(evidence / "exact_one_call_benchmark.csv")
curves = curves[curves.capacity_kwh.between(2.49, 6.01)]
feasible = curves.dropna(subset=["deterministic_calls", "randomized_calls"])
budget = pd.read_csv(evidence / "Randomized_Request_Budget.csv")
example = feasible.iloc[(feasible.capacity_kwh - 4.25).abs().argmin()]
fig, (risk, calls, capacity) = canvas()
x = curves.capacity_kwh
risk.step(x, 100 * curves.no_call_risk, where="post", color=gray, label="Battery only")
risk.step(
    x,
    100 * curves.one_call_min_risk,
    where="post",
    color=blue,
    label="Earliest request",
)
risk.axhline(5, color=orange, ls=":", lw=1.2)
risk.text(2.62, 6.1, "5% ceiling", ha="left", color=orange, fontsize=8)
risk.set(xlabel="Battery capacity (kWh)", ylabel="Interruption risk (%)", ylim=(0, 24))
risk.legend(frameon=False, fontsize=7.5)
x = feasible.capacity_kwh
calls.plot(x, 100 * feasible.deterministic_calls, color=blue, label="Deterministic")
calls.plot(x, 100 * feasible.randomized_calls, color=teal, ls="--", label="Randomized")
calls.fill_between(
    x,
    0,
    100 * feasible.early_calls_battery_sufficient,
    color="#eac69c",
    label="Battery would suffice",
)
calls.scatter(
    [example.capacity_kwh],
    [100 * example.deterministic_calls],
    color=blue,
    s=17,
    zorder=4,
)
calls.set(
    xlabel="Battery capacity (kWh)",
    ylabel="Requests per 100 outages",
    ylim=(0, 43),
    xlim=(4.1, 5.4),
)
calls.legend(frameon=False, fontsize=7.1, loc="upper right")
for style, color, group in [("-", blue, "Deterministic"), ("--", teal, "Randomized")]:
    part = budget[budget["class"] == group].sort_values("request_budget")
    capacity.step(
        100 * part.request_budget,
        part.capacity_kwh,
        where="post",
        ls=style,
        color=color,
        label=group,
    )
capacity.set(xlabel="Budget per 100 outages", ylabel="Min. tested capacity (kWh)")
capacity.legend(frameon=False, fontsize=7.5)
finish(
    fig,
    (risk, calls, capacity),
    ["(a) Risk floor", "(b) Requests at the risk limit", "(c) Capacity frontier"],
    "Figure_2.pdf",
)

from matplotlib.lines import Line2D

contexts = ["residential", "workplace", "commercial", "mixed"]
clabel = ["Residential", "Workplace", "Commercial", "Mixed"]
colors = ["#626e7d", "#3378a5", "#b66417", "#207c6b"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#647180",
        "text.color": "#23313c",
        "axes.labelcolor": "#23313c",
        "xtick.color": "#344351",
        "ytick.color": "#344351",
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)
tech = pd.read_csv(evidence / "Table02_Technical_Substitution.csv")
q = pd.read_csv(evidence / "qualification_all_candidates.csv")
fig = plt.figure(figsize=(7.5, 4.25))
a = fig.add_axes([0.10, 0.66, 0.89, 0.23])
xx = np.arange(4)
width = 0.19
plotted = []
for j, arch in enumerate(["Stationary", "Local", "On-call", "Hybrid"]):
    vals = []
    for ctx in contexts:
        z = tech[(tech.context == ctx) & (tech.architecture == arch)].iloc[0]
        vals.append(z.capacity_kwh)
        plotted.append(
            {
                "context": ctx,
                "architecture": arch,
                "n_ev": int(z.n_ev),
                "capacity_kwh": z.capacity_kwh,
            }
        )
    bars = a.bar(
        xx + (j - 1.5) * width, vals, width, color=colors[j], label=arch, zorder=3
    )
    for b, v in zip(bars, vals):
        a.text(
            b.get_x() + b.get_width() / 2,
            v + 0.08,
            f"{v:g}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
a.set(
    xticks=xx,
    xticklabels=clabel,
    ylim=(0, 6.8),
    yticks=[0, 2, 4, 6],
    ylabel="Battery energy\ncapacity (kWh)",
)
a.grid(axis="y", alpha=0.15)
a.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.14),
    ncol=4,
    frameon=False,
    handlelength=1.2,
    columnspacing=1.7,
)
a.text(
    0.5,
    -0.39,
    "(a) Capacity comparison",
    transform=a.transAxes,
    ha="center",
    fontweight="bold",
)
palette = {
    "certified infeasible": "#a43e40",
    "unresolved": "#8c939b",
    "qualified feasible": "#207c6b",
}
marker = {"certified infeasible": "x", "unresolved": "D", "qualified feasible": "s"}
for ar in [1, 2, 3]:
    ax = fig.add_axes([0.10 + (ar - 1) * 0.31, 0.17, 0.27, 0.25])
    for ci, ctx in enumerate(contexts):
        z = q[(q.context == ctx) & (q.arch == ar) & (q.n_ev == 5)]
        first = True
        for B, g in z.groupby("capacity_kwh"):
            s = (
                "qualified feasible"
                if (g.status == "qualified feasible").any()
                else "certified infeasible"
                if (g.status == "certified infeasible").any()
                else "unresolved"
            )
            ax.scatter(
                B,
                ci,
                marker=marker[s],
                s=20,
                color=palette[s],
                facecolors="none" if s == "unresolved" else palette[s],
                linewidths=0.8,
            )
            if first and s == "qualified feasible":
                ax.scatter(
                    B, ci, s=56, facecolors="none", edgecolors="#23313c", linewidths=0.8
                )
                first = False
    ax.set(
        xlim=(0.1, 8.4),
        ylim=(4.0, -0.55),
        xticks=[1, 3, 5, 7],
        yticks=range(4),
        yticklabels=["Res.", "Work", "Comm.", "Mixed"] if ar == 1 else [],
        xlabel="Battery capacity (kWh)",
    )
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=0.15)
    ax.text(
        0.5,
        -0.51,
        ["(b) Local", "(c) On-call", "(d) Hybrid"][ar - 1],
        ha="center",
        transform=ax.transAxes,
        fontweight="bold",
    )
fig.legend(
    handles=[
        Line2D([], [], marker=marker[s], color=palette[s], ls="", label=v)
        for s, v in zip(palette, ["Excluded", "Unresolved", "Qualified"])
    ],
    loc="center",
    bbox_to_anchor=(0.54, 0.50),
    ncol=3,
    frameon=False,
    fontsize=8.5,
)
fig.savefig(
    root / "generated/Figure_3.pdf", metadata={"CreationDate": None, "ModDate": None}
)
plt.close(fig)

ctx = contexts
lab = ["Res.", "Work", "Comm.", "Mixed"]
a = evidence
x = pd.read_csv(a / "Planning_Decisions.csv")
pool = pd.read_csv(evidence / "All_Retained_Policies.csv")
w = pd.read_csv(evidence / "Window_Bound_Summary.csv")
colors = ["#3378a5", "#b77735", "#7965a6", "#207c6b"]
marks = ["o", "s", "^", "D"]
fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.8))
fig.subplots_adjust(left=0.075, right=0.99, top=0.70, bottom=0.29, wspace=0.46)
for c, col, mk in zip(ctx, colors, marks):
    z = x[(x.context == c) & (x.outages_per_year == 12)]
    axes[0].plot(100 * z.q_bar, z.capacity_kwh, color=col, marker=mk, ms=3.5, lw=1.2)
    z = pool[
        (pool.context == c) & (pool.q_bar == 0.1) & (pool.arch > 0) & pool.qualified
    ]
    nus = np.linspace(6, 96, 181)
    cost = np.min(
        z.fixed_cost.to_numpy()[:, None]
        + z.episode_cost_upper.to_numpy()[:, None] * nus,
        axis=0,
    )
    axes[1].plot(
        nus, cost, color=col, marker=mk, markevery=[0, 12, 36, 84, 180], ms=3.5, lw=1.2
    )
z = x[(x.context == ctx[0]) & (x.outages_per_year == 12)]
axes[0].plot(
    100 * z.q_bar, z.stationary_B, color="#4a5661", ls="--", marker="x", ms=4, lw=1.2
)
z = x[(x.context == ctx[0]) & (x.q_bar == 0.1)]
axes[1].plot(
    z.outages_per_year,
    z.stationary_cost_upper,
    color="#4a5661",
    ls="--",
    marker="x",
    ms=4,
    lw=1.2,
)
axes[1].axhline(z.stationary_fixed_cost_lower.iloc[0], color="#4a5661", ls=":", lw=1.2)
axes[0].set(
    xlabel="Long-outage probability bound (%)",
    ylabel="Selected battery capacity (kWh)",
    xticks=[0, 10, 20],
    yticks=[0, 20, 40, 60],
    ylim=(0, 62),
)
axes[1].set(
    xlabel="Independent outages/year",
    ylabel="Annual cost bound (EUR/year)",
    xticks=[6, 48, 96],
    ylim=(600, 2500),
)
z = w.set_index("context").loc[ctx]
yy = np.arange(4)
axes[2].barh(
    yy - 0.16,
    z.window_exclusion_through_kwh,
    height=0.28,
    color="#b45859",
    label="Excluded through",
)
axes[2].barh(
    yy + 0.16,
    z.first_qualified_local_kwh,
    height=0.28,
    color="#207c6b",
    label="Risk-qualified",
)
for i, (_, v) in enumerate(z.iterrows()):
    for off, val in [
        (-0.16, v.window_exclusion_through_kwh),
        (0.16, v.first_qualified_local_kwh),
    ]:
        axes[2].text(val + 0.8, i + off, f"{val:g}", va="center", fontsize=7.5)
axes[2].set(
    yticks=yy,
    yticklabels=lab,
    xlim=(0, 57),
    xticks=[0, 24, 48],
    ylim=(3.6, -0.6),
    xlabel="Battery capacity (kWh)",
)
axes[2].legend(
    loc="lower center", bbox_to_anchor=(0.5, 1.04), frameon=False, fontsize=7.8
)
for i, ax in enumerate(axes):
    ax.grid(axis="y" if i < 2 else "x", alpha=0.15)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_fontsize(8.5)
    ax.yaxis.label.set_fontsize(8.5)
    ax.text(
        0.5,
        -0.44,
        ["(a) Selected capacity", "(b) Costs at 10% bound", "(c) Parked-only, N=5"][i],
        transform=ax.transAxes,
        ha="center",
        fontweight="bold",
        fontsize=8.2,
    )
handles = [
    Line2D([], [], color=col, marker=mk, label=c.capitalize(), lw=1.2)
    for c, col, mk in zip(ctx, colors, marks)
] + [
    Line2D([], [], color="#4a5661", ls="--", marker="x", label="Exact stationary"),
    Line2D([], [], color="#4a5661", ls=":", label="Stationary capital"),
]
fig.legend(
    handles=handles,
    bbox_to_anchor=(0.37, 1),
    loc="upper center",
    ncol=3,
    frameon=False,
    fontsize=7.7,
    columnspacing=1.0,
)
fig.savefig(
    root / "generated/Figure_4.pdf", metadata={"CreationDate": None, "ModDate": None}
)
plt.close(fig)
