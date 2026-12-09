"""Build the manuscript's figure and tables from experiments/results.

    python experiments/make_figures.py   # writes paper/figures/ and prints Markdown tables
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "experiments", "results")
FIGURES = os.path.join(ROOT, "paper", "figures")

ON, OFF = "#257de0", "#f47230"  # categorical slots 1 and 2
TEXT, TEXT2 = "#191919", "#666666"

LABELS = {
    "point": "Point (1 grid point, 168 h)",
    "region": "US box (all 168 h)",
    "day": "One day (global)",
    "hour": "One hour (global)",
    "region_day": "US box, one day",
    "full": "No filter (full scan)",
}


def load(kind, name):
    with open(os.path.join(RESULTS, kind, f"{name}.jsonl")) as f:
        return [json.loads(line) for line in f]


def pushdown_figure():
    rows = load("warm", "pushdown")
    order = ["point", "region", "day", "hour", "region_day", "full"]
    on = {r["query"]: r["median_s"] for r in rows if r["pushdown"]}
    off = {r["query"]: r["median_s"] for r in rows if not r["pushdown"]}
    fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=200)
    height = 0.36
    for i, q in enumerate(order):
        y = len(order) - 1 - i
        for value, color, dy in ((off[q], OFF, height / 2 + 0.02), (on[q], ON, -height / 2 - 0.02)):
            ax.barh(y + dy, value, height=height, color=color, edgecolor="white", linewidth=1)
            ax.text(value + 0.08, y + dy, f"{value:.2f} s", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABELS[q] for q in reversed(order)], fontsize=8, color=TEXT)
    ax.set_xlabel("Median query time (s), 4 cores, warm cache", fontsize=8, color=TEXT2)
    ax.tick_params(axis="x", labelsize=7, colors=TEXT2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.xaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(off.values()) * 1.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=OFF), plt.Rectangle((0, 0), 1, 1, color=ON)]
    ax.legend(handles, ["Pushdown off", "Pushdown on"], fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, "pushdown.png"))


def tables():
    out = []
    warm = {(r["query"], r["pushdown"]): r for r in load("warm", "pushdown")}
    cold = {(r["query"], r["pushdown"]): r for r in load("cold", "pushdown")}
    out.append("| Query | Rows returned | Rows read (on / off) | Files read (on / off) | Warm on / off (s) | Speed-up | Cold on / off (s) |")
    out.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for q in ["point", "region", "day", "hour", "region_day", "full"]:
        a, b = warm[(q, True)], warm[(q, False)]
        c, d = cold[(q, True)], cold[(q, False)]
        out.append(
            f"| {LABELS[q]} | {a['result']['rows']:,} | {a['planned']['rows']:,} / {b['planned']['rows']:,} | "
            f"{a['planned']['files']} / {b['planned']['files']} | {a['median_s']:.2f} / {b['median_s']:.2f} | "
            f"{b['median_s'] / a['median_s']:.1f}x | {c['median_s']:.2f} / {d['median_s']:.2f} |"
        )
    out.append("")
    out.append("| Query | Schema | Columns | Files opened | Median (s) |")
    out.append("| --- | --- | ---: | ---: | ---: |")
    for r in load("warm", "pruning"):
        out.append(f"| {LABELS[r['query']]} | {r['schema']} | {r['columns']} | {r['planned']['files']} | {r['median_s']:.2f} |")
    out.append("")
    out.append("| Query | 1 core (s) | 2 cores (s) | 4 cores (s) | Speed-up at 4 |")
    out.append("| --- | ---: | ---: | ---: | ---: |")
    scaling = {(r["query"], r["cores"]): r["median_s"] for r in load("warm", "scaling")}
    for q in ["full", "region"]:
        s = [scaling[(q, c)] for c in (1, 2, 4)]
        out.append(f"| {LABELS[q]} | {s[0]:.2f} | {s[1]:.2f} | {s[2]:.2f} | {s[0] / s[2]:.1f}x |")
    out.append("")
    out.append("| chunkSize (h) | Partitions | Median (s) |")
    out.append("| ---: | ---: | ---: |")
    for r in load("warm", "chunks"):
        out.append(f"| {r['chunk']} | {r['partitions']} | {r['median_s']:.2f} |")
    out.append("")
    out.append("| Query | netCDF4 + NumPy, warm (s) | cold (s) | Connector, pushdown on, warm (s) |")
    out.append("| --- | ---: | ---: | ---: |")
    native_w = {r["query"]: r["median_s"] for r in load("warm", "native")}
    native_c = {r["query"]: r["median_s"] for r in load("cold", "native")}
    for q in ["point", "region", "full"]:
        out.append(f"| {LABELS[q]} | {native_w[q]:.2f} | {native_c[q]:.2f} | {warm[(q, True)]['median_s']:.2f} |")
    out.append("")
    out.append("| Region | Output rows | Median (s) |")
    out.append("| --- | ---: | ---: |")
    for r in load("warm", "daily"):
        out.append(f"| {r['region']} | {r['result']['rows']:,} | {r['median_s']:.2f} |")
    return "\n".join(out)


if __name__ == "__main__":
    pushdown_figure()
    print(tables())
