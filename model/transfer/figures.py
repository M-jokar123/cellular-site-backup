from analyze import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#A3B4BE",
        "axes.labelcolor": "#192f41",
        "xtick.color": "#364e5e",
        "ytick.color": "#364e5e",
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.titlepad": 9,
        "legend.frameon": False,
    }
)
navy, teal, orange, blue, grey = "#19334A", "#007769", "#BC4F23", "#3569A0", "#788898"
pal = {"Local": blue, "On-call": orange, "Hybrid": teal}
figdir = Path("plots")
figdir.mkdir(exist_ok=True)


def save(f, name):
    for ext in ["pdf", "png", "svg"]:
        f.savefig(figdir / (name + "." + ext), dpi=320, facecolor="white")
    plt.close(f)


def draw(ax, title, y):
    ax.grid(axis="y", color="#dfe6e9", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=navy)
    ax.set_ylabel(y)


def strip(ax, i, x, color):
    x = np.sort(np.array(x))
    q = np.percentile(x, [10, 25, 50, 75, 90])
    ax.vlines(i, q[0], q[4], color=color, lw=1.3)
    ax.vlines(i, q[1], q[3], color=color, lw=11)
    ax.plot([i - 0.085, i + 0.085], [q[2], q[2]], c="white", lw=1.8, zorder=6)
    ax.scatter(
        i + np.random.default_rng(77).uniform(-0.155, 0.155, len(x)),
        x,
        c=color,
        alpha=0.27,
        s=6,
        edgecolors="none",
    )
    ax.scatter(
        i, q[2], s=18, marker="D", color=color, edgecolor="white", lw=0.6, zorder=7
    )


def twin():
    f, axs = plt.subplots(1, 2, figsize=(7.1, 2.95))
    f.subplots_adjust(left=0.095, right=0.98, bottom=0.2, top=0.855, wspace=0.35)
    return f, axs


loads = (
    pd.read_csv("site_results.csv").query("case!='SK_RU045'").set_index("site").mean_kW
)
f, ax = twin()
for j, title in enumerate(["(a) Empirical durations", "(b) 10% at 24 hours"]):
    draw(ax[j], title, "Battery capacity (kWh)")
    v = s[s["tail"] == j].set_index("site").B0
    ax[j].scatter(loads[v.index], v, c=navy, s=17, marker="s", label="Battery only")
    v = t[(t["tail"] == j) & (t.arch == "Hybrid")].groupby("site").B.median()
    ax[j].scatter(
        loads[v.index],
        v,
        c=teal,
        s=21,
        edgecolor="white",
        linewidth=0.35,
        label="Hybrid",
    )
    ax[j].set(xlabel="Mean site load (kW)", ylim=(0, [14, 115][j]))
    ax[j].legend(loc="upper left", fontsize=8, handletextpad=0.1)
save(f, "01_capacity")
f, ax = twin()
for j, title in enumerate(["(a) Empirical durations", "(b) 10% at 24 hours"]):
    draw(ax[j], title, "Annual cost ratio")
    ax[j].axhline(1, c=navy, lw=1.2, ls="--")
    for i, (ar, col) in enumerate(pal.items()):
        v = t[(t["tail"] == j) & (t.arch == ar)]
        strip(ax[j], i, v.costU / v.cost0, col)
    ax[j].set(xticks=range(3), xticklabels=list(pal), xlim=(-0.48, 2.48))
save(f, "02_cost")
stress = read("stress?.csv")
assert len(stress) == len(e[e["tail"] == 1]) * 4
stress["group"] = np.where(stress.site.str.startswith("SK"), "SK", "IT")
stress["p"] = [
    binomtest(int(w), int(w + l), 0.5).pvalue if w + l else 1
    for w, l in zip(stress.harmed, stress.rescued)
]
stress["adj_p"] = np.minimum(1, stress.p * 552)
stress.to_csv(out / "independent_stress.csv", index=False)
f, ax = twin()
for j, title in enumerate(["(a) All outages", "(b) Only 24-hour outages"]):
    draw(ax[j], title, "Interruption probability (%)")
    if j == 0:
        ax[j].axhline(5, ls="--", c=navy, lw=1.1)
    for i, label in enumerate(["ind50", "shared50", "ind30", "shared30"]):
        v = stress[stress.scenario == label]
        strip(ax[j], i, v[["risk", "risk24"][j]] * 100, teal if i % 2 == 0 else orange)
    ax[j].set(
        xticks=range(4),
        xticklabels=["Ind.\n50%", "Shared\n50%", "Ind.\n30%", "Shared\n30%"],
        xlim=(-0.45, 3.45),
    )
save(f, "03_consent")
f, ax = twin()
for j, variant in enumerate(["derate", "upgrade"]):
    draw(
        ax[j],
        ["(a) Derating to 2.736 kW", "(b) Upgrade to 5 kW"][j],
        "Risk change (percentage points)",
    )
    v = port[port.variant == variant]
    ax[j].axhline(0, c=grey, ls="--", lw=1)
    for g, col in [("IT", blue), ("SK", orange)]:
        w = v[v.group == g]
        ax[j].scatter(loads[w.site], w.delta_pp, c=col, s=9, alpha=0.65, label=g)
    ax[j].set(xlabel="Mean site load (kW)")
    ax[j].legend(fontsize=8, loc="best", handletextpad=0.15)
save(f, "04_port")
print(
    stress.groupby("scenario").agg(
        n=("risk", "size"),
        med=("risk", "median"),
        tailrisk=("risk24", "median"),
        above=("L", lambda x: (x > 0.05).sum()),
        below=("U", lambda x: (x <= 0.05).sum()),
        significant=("adj_p", lambda x: (x < 0.05).sum()),
    )
)
