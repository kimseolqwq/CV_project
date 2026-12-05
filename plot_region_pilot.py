"""Plot paired image-level gains over the edge rule at the same heavy-model input area."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compact", type=Path)
    parser.add_argument("rlfn", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    a, b = [json.loads(p.read_text()) for p in (args.compact, args.rlfn)]
    ids = a["validation_ids"]
    if b["validation_ids"] != ids:
        raise ValueError("Mismatched validation crops")
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 5.5), sharex=True, sharey=True, layout="constrained")
    for ax, summary, model in zip(axes, (a, b), ("CompactSR", "RLFN")):
        rows = summary["per_image"]
        if [r["image"] for r in rows] != ids:
            raise ValueError("Mismatched row ordering")
        x = np.arange(len(rows))
        ax.axhline(0, lw=0.9, color="#465058")
        for method, offset, marker, color in [("learned", -.10, "o", "#146d90"), ("oracle", .10, "x", "#b54e1b")]:
            diff = [r["scores"][method]["psnr_y"] - r["scores"]["edge"]["psnr_y"] for r in rows]
            ax.scatter(x + offset, diff, marker=marker, s=33, color=color, zorder=3)
        paired = summary["paired"]["learned_minus_edge"]
        ax.set_title(f"{model}    Mean learned gain {paired['delta_db']:+.3f} dB", loc="left", fontsize=11)
        ax.set_ylabel("PSNR-Y gain (dB)")
        ax.grid(axis="y", color="#d8dddf", linewidth=.6, alpha=.8)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(handles=[Line2D([], [], color="#146d90", marker="o", linestyle="none", label="Learned selection"),
                            Line2D([], [], color="#b54e1b", marker="x", linestyle="none", label="Oracle using HR")],
                   loc="upper right", frameon=False, ncols=2)
    axes[1].set_xticks(np.arange(len(ids)), [f"{i:04}" for i in ids], rotation=45, ha="right")
    axes[1].set_xlabel("DIV2K validation image (one center crop per image)")
    fig.savefig(args.output, dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
