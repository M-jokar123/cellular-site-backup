import pandas as pd, numpy as np, glob, os
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#bec9d0",
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#1a3745",
        "xtick.color": "#364956",
        "ytick.color": "#364956",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
navy = "#183348"
teal = "#007c70"
orange = "#be4c24"
blue = "#376a9b"
os.makedirs("plots", exist_ok=True)


def panels():
    f, ax = plt.subplots(1, 2, figsize=(7.1, 2.95))
    f.subplots_adjust(left=0.097, right=0.982, bottom=0.185, top=0.855, wspace=0.37)
    return f, ax


def frame(ax, title, y):
    ax.set_title(title, loc="left", pad=10, color=navy)
    ax.set_ylabel(y)
    ax.grid(axis="y", color="#dfe6ea", lw=0.6)
    ax.set_axisbelow(True)


def save(f, name):
    for ext in ["png", "pdf", "svg"]:
        f.savefig("plots/" + name + "." + ext, dpi=330)
    plt.close(f)


nom = pd.read_csv("tables/nominal_minimum.csv")
f, ax = panels()
for a, col, t, y, lim in zip(
    ax,
    ["B", "calls"],
    ["(a) Battery size", "(b) Dispatch burden"],
    ["Mean capacity (kWh)", "Mean calls per outage"],
    [7, 2.5],
):
    frame(a, t, y)
    z = nom.groupby("policy")[col].mean()
    bars = a.bar(range(3), z, color=[orange, blue, teal], width=0.64)
    a.bar_label(bars, fmt="%.2f", padding=3)
    a.set(
        xticks=range(3), xticklabels=["Immediate", "75% SOC", "Deadline"], ylim=(0, lim)
    )
    a.tick_params(axis="x", labelsize=8)
save(f, "F1_dispatch")
f, ax = panels()
q = pd.read_csv("threshold.csv")
q["sample"] = np.where(q.site.str.startswith("SK"), "Slovakia", "Italy")
for a, title, g in zip(
    ax,
    ["(a) Sito9, Italy", "(b) Slovak sites, median"],
    [q[q.site == "Sito9"], q[q["sample"] == "Slovakia"]],
):
    frame(a, title, "Battery only (kWh)")
    for i, color in zip([0.025, 0.05, 0.1], [blue, orange, teal]):
        v = g[g.epsilon == i].groupby("q").B.median()
        a.plot(v.index * 100, v, "o-", color=color, ms=3, label=f"{100 * i:g}%")
    a.set(
        xlim=(-0.2, 15.2),
        xlabel="24-hour share (%)",
        xticks=[0, 2.5, 5, 7.5, 10, 12.5, 15],
    )
    a.legend(ncol=3, fontsize=7.5, loc="upper left", columnspacing=0.7, handlelength=1)
    a.set_ylim(0, 1.3 * g.B.max())
save(f, "F2_threshold")
f, ax = panels()
caps = pd.read_csv("tables/matched_tail.csv")
for a, title, y in zip(
    ax,
    ["(a) EV cost advantage", "(b) Outage severity"],
    ["Median margin (%)", "Mean unpowered hours¹"],
):
    frame(a, title, y)
for name, col, marker in [("coarse", blue, "o"), ("refined", teal, "s")]:
    z = caps[caps.search == name].groupby("limit").median(numeric_only=True).iloc[::-1]
    for a, y in zip(ax, ["adv_cont", "longEID"]):
        a.plot(range(6), z[y], color=col, marker=marker, label=name.capitalize(), ms=4)
        a.set(
            xticks=range(6),
            xticklabels=["None", "40", "30", "20", "10", "5"],
            xlabel="Additional 24-hour risk limit (%)",
        )
ax[1].set_ylabel("Unpowered time (h)")
ax[0].axhline(0, c=navy, lw=0.9, ls="--")
ax[1].legend(fontsize=8)
save(f, "F3_reliability")
f, ax = panels()
df = pd.concat([pd.read_csv(x) for x in glob.glob("stress?.csv")])
df.to_csv("tables/stress.csv", index=False)
for a, title, site in zip(
    ax, ["(a) Sito9, 32 kWh", "(b) SK126, 64 kWh"], ["Sito9", "SK126"]
):
    z = (
        df[(df.site == site) & (df.setup == 0.5) & (df.port == 3.42) & (df.shock == 0)]
        .groupby(["p", "N"])
        .risk.median()
        .unstack()
        * 100
    )
    cmap = LinearSegmentedColormap.from_list("risk", [teal, "#f6f7f3", orange])
    a.imshow(z, cmap=cmap, vmin=0, vmax=10, aspect="auto")
    for j in range(len(z)):
        for k in range(6):
            v = z.iloc[j, k]
            a.text(
                k,
                j,
                "%.1f" % v,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(v - 5) > 3 else navy,
            )
    a.set(
        xticks=range(6),
        xticklabels=z.columns,
        yticks=range(5),
        yticklabels=[f"{100 * x:g}%" for x in z.index],
        xlabel="Enrolled EVs",
        ylabel="Long-event consent",
    )
    a.set_title(title, loc="left", pad=10, color=navy)
    a.grid(False)
save(f, "F4_fleet")
f, ax = panels()
g = pd.read_csv("tables/gaps.csv")
for a, site, title in zip(ax, ["Sito9", "SK126"], ["(a) Sito9", "(b) SK126"]):
    v = g[g.site == site].sort_values(["context", "arch"])
    frame(a, title, "Capacity (kWh)")
    for j, (k, c, m) in enumerate(
        [("prefix", blue, "o"), ("LP", orange, "x"), ("B", teal, "D")]
    ):
        a.scatter(
            np.arange(4) + (j - 1) * 0.12,
            v[k],
            c=c,
            marker=m,
            label={"prefix": "Prefix", "LP": "Window", "B": "Policy"}[k],
            s=28,
        )
    a.set_xticks(range(4), ["C-H", "C-L", "R-H", "R-L"])
    a.set_ylim(0, v.B.max() * 1.28)
    a.legend(ncol=3, fontsize=7.5, loc="upper left", columnspacing=0.7, handlelength=1)
save(f, "F5_bounds")
