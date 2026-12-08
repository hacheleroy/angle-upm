"""Plot window-level steering-span results from the saved gap-change CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output path stem")
    args = parser.parse_args()
    with args.csv.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if float(row["receive_c"]) == .32]
    expected = {43: 4, 45: 4}
    if {m: sum(int(row["mouse"]) == m for row in rows) for m in expected} != expected:
        parser.error("Expected four windows per mouse at receive c = 0.32.")

    methods = (("ang", "Angle-UPM", "#24597D", -.085),
               ("angcal", "Calibrated Angle-UPM", "#A34336", .085))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True)
    for panel, ax, metric, title in zip(
        ("a", "b"), axes, ("signed_cnr", "auc"), ("Signed CNR", "ROC AUC")
    ):
        ax.set_title(f"({panel}) {title}", loc="left", fontweight="semibold")
        ax.axhline(0, color=".34", linewidth=.8, linestyle="--", zorder=1)
        ax.grid(axis="y", color=".90", linewidth=.6, zorder=0)
        for group, mouse in enumerate(expected):
            windows = sorted((r for r in rows if int(r["mouse"]) == mouse),
                             key=lambda r: float(r["start_s"]))
            for j, row in enumerate(windows):
                color_marker = "D" if row["original"].lower() == "true" else "o"
                positions, values = [], []
                for key, _, color, offset in methods:
                    value = row[f"{key}_{metric}_gap_reduction"]
                    if value.strip():
                        position = group + (j - 1.5) * .18 + offset * .46
                        positions.append(position)
                        values.append(float(value))
                        ax.scatter(position, float(value), c=color, marker=color_marker,
                                   s=26, linewidths=.55, edgecolors="white", zorder=3)
                if len(positions) == 2:
                    ax.plot(positions, values, color=".68", linewidth=.65, zorder=2)
        ax.set(xlim=(-.46, 1.46), xticks=(0, 1),
               xticklabels=("Mouse 43\n3 of 4 windows", "Mouse 45\n4 of 4 windows"))
        ax.set_ylabel("Receive–angle gap reduction")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.spines[["top", "right"]].set_visible(False)

    legend = [Line2D([], [], color=color, marker="o", linestyle="none", label=label)
              for _, label, color, _ in methods]
    legend += [Line2D([], [], color=".32", marker="D", linestyle="none", label="Original window")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .985),
               ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.12, right=.98, bottom=.22, top=.80, wspace=.40)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(args.out.with_suffix(suffix), dpi=300)
    plt.close(fig)
    print(f"Wrote {args.out.with_suffix('.pdf')} and {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
