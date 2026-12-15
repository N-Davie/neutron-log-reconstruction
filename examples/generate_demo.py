"""Generate a public synthetic CSV and its portfolio preview; no field inputs."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reconstruct import demo, reconstruct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = demo()
    data.to_csv(args.out / "synthetic_well.csv", index=False, float_format="%.8g")
    out, scores, audit = reconstruct(data, "MD", "NK", "RHOB", "GR", ["BK"], (1600, 1630), 5)
    scores.to_csv(args.out / "metrics.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4.5), layout="constrained")
    fig.suptitle("Neutron log reconstruction  |  synthetic well", fontweight="bold")
    local = out[out.MD.between(1710, 1750)]
    gap = local.NK_SOURCE.eq("predicted")
    for ax, title in zip(axes, ["A  Input gap", "B  Gap filled", "C  Blind interval"]):
        ax.set(title=title, xlabel="Neutron response (fraction)", ylabel="MD (m)")
        ax.grid(alpha=.22)
        ax.invert_yaxis()
    for ax in axes[:2]:
        ax.axhspan(1720, 1740, color="#e8eef5")
        ax.plot(local.NK, local.MD, color="#24384a", label="Input samples")
        ax.set(xlim=(.04, .53), ylim=(1750, 1710))
    axes[1].plot(local.NK_FILLED.where(gap), local.MD, color="#bd4c23", label="MLP fill")
    axes[2].plot(audit.predicted, audit.MD, color="#bd4c23", alpha=.8, label="Blind MLP")
    axes[2].plot(audit.measured, audit.MD, color="#24384a", lw=1, label="Synthetic reference")
    for ax in axes:
        ax.legend(loc="lower right", fontsize=8)
    fig.savefig(args.out / "synthetic_preview.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
