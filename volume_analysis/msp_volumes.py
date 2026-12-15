import argparse
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GOLDEN_RATIO = 1.61803398875
CM_TO_INCH = 0.393701

def get_fontsizes(base: int = 8, offset: int = 2) -> dict[str, int]:
    """Get fontsizes that can be used to update the matplotlib rcParams.

    This is essentially taken from the tueplots package v0.0.14.
    """
    return {
        "font.size": base,
        "axes.labelsize": base,
        "legend.fontsize": base - offset,
        "xtick.labelsize": base - offset,
        "ytick.labelsize": base - offset,
        "axes.titlesize": base,
    }

def get_figsizes(
    nrows: int = 1,
    ncols: int = 1,
    aspect_ratio: float = GOLDEN_RATIO,
    width: float = 17.0,
    pad: float = 0.005,
    unit: Literal["cm", "in"] = "cm",
    constrained_layout: bool = True,
    tight_layout: bool = True,
    individual: bool = False,
) -> dict[str, Any]:
    """Get figure sizes that can be used to update the matplotlib rcParams.

    This is heavily inspired by the tueplots package v0.0.14.
    """
    if unit == "cm":
        width *= CM_TO_INCH
        pad *= CM_TO_INCH

    subplot_width = width / ncols
    height = subplot_width / aspect_ratio

    if not individual:
        height *= nrows

    return {
        "figure.figsize": (width, height),
        "figure.constrained_layout.use": constrained_layout,
        "figure.autolayout": tight_layout,
        "savefig.bbox": "tight",
        "savefig.pad_inches": pad,
    }

parser = argparse.ArgumentParser()
parser.add_argument(
    "--start",
    dest="start",
    type=int,
    help="Which start in the optimisation should be considered.",
    default=0
)
def main():
    """Plot the figures for volume ratios assessing MSP detection performance."""
    args = parser.parse_args()
    start = args.start

    df_volumes = pd.read_csv(
        "msp_pipeline/metrics/metrics.csv",
        header=[0]
    )
    df_volumes = df_volumes.loc[df_volumes["start"].eq(start)]
    if df_volumes.empty:
        raise ValueError(f"No rows with start {start} in the metrics file.")

    # calculate volume ratios
    for structure in ["Spinal_Cord", "Mandible"]:
        df_volumes[f"{structure}_ratio"] = (
            df_volumes[[f"{structure}_left_cc", f"{structure}_right_cc"]].min(axis=1) / 
            df_volumes[[f"{structure}_left_cc", f"{structure}_right_cc"]].max(axis=1)
        )

    nrows, ncols = 1, 2
    plt.rcParams.update(get_fontsizes(base = 9))
    plt.rcParams.update(
        get_figsizes(
            nrows=nrows,
            ncols=ncols,
            aspect_ratio=1.25,
            width=17,
            constrained_layout=False,
            tight_layout=True,
        )
    )
    output_path = "volume_analysis/msp_performance_assessment.pdf"
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        sharex='col',
    )
    fig.suptitle("OPSCC patients", fontweight='bold', y=0.93)

    ax = axes.flatten()

    for i, structure in enumerate(["Mandible", "Spinal_Cord"]):
        n, _, _ = ax[i].hist(
            df_volumes[f"{structure}_ratio"],
            range=(0,1), bins=20, edgecolor='black'
        )
        median = np.nanmedian(df_volumes[f"{structure}_ratio"])
        ax[i].vlines(
            median, 0, np.max(n) + 1.05, colors='red', linewidth=2,
            linestyles='dashed', label=f'median = {median:.2f}'
        )
        count = df_volumes[f"{structure}_ratio"].notna().sum()
        ax[i].set_title(f'{structure.replace("_", " ")} (N = {count})', fontweight='bold')
        ax[i].legend()
        ax[i].set_xlabel('Ratio volumes')
        ax[i].grid()

    ax[0].set_ylabel('Number of patients')

    # no creation date, such that identical figures have identical hashes in dvc
    plt.savefig(output_path, bbox_inches='tight', metadata={'CreationDate': None})

if __name__ == "__main__":
    main()
