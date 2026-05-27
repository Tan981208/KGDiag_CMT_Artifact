from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"


def main():
    graph_img = mpimg.imread(FIG_DIR / "root_cause_graph_case.png")
    heatmap_img = mpimg.imread(FIG_DIR / "relation_attribution_heatmap.png")

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(3.45, 5.25),
        gridspec_kw={"height_ratios": [1.12, 1.0], "hspace": 0.06},
    )

    for ax, img, label in zip(
        axes,
        [graph_img, heatmap_img],
        ["(a)", "(b)"],
    ):
        ax.imshow(img)
        ax.axis("off")
        ax.text(
            0.01,
            0.985,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=1.2),
        )

    out = FIG_DIR / "graph_relation_diagnosis_combined.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
