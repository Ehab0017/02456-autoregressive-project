"""The guidance trade-off: family membership against structural plausibility.

    uv run python plot_guidance.py --family HU

Reads the guided sample CSVs in results/sequences/ and, where they have been
folded, the matching results/eval/<name>/summary.csv.
"""

import argparse
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def collect(family, sequences_dir, eval_dir, prefix="guided"):
    rows = []
    for path in sorted(sequences_dir.glob(f"{prefix}_{family}_lam*.csv")):
        samples = pd.read_csv(path)
        lam = float(samples["lam"].iloc[0])

        row = {"lam": lam, "n": len(samples), "name": path.stem}
        if "predicted_family" in samples:
            row["frac_target"] = float((samples["predicted_family"] == family).mean())
        row["mean_length"] = float(samples["sequence"].str.len().mean())

        summary_path = eval_dir / path.stem / "summary.csv"
        if summary_path.exists():
            summary = pd.read_csv(summary_path).iloc[0]
            for column in ("mean_plddt", "nearest_identity_median",
                           "frac_valid", "frac_unique"):
                if column in summary:
                    row[column] = float(summary[column])
        rows.append(row)

    if not rows:
        raise SystemExit(f"no {prefix}_{family}_lam*.csv in {sequences_dir}")
    return pd.DataFrame(rows).sort_values("lam").reset_index(drop=True)


def plot(table, family, out, symbol="$\\lambda$"):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))

    membership = ax.plot(table["lam"], table["frac_target"], marker="o",
                         markersize=4, linewidth=1.8, color="#1f77b4",
                         label=f"predicted {family}")
    ax.set_xlabel(f"Guidance strength {symbol}")
    ax.set_ylabel(f"Share predicted as {family}", color="#1f77b4")
    ax.set_ylim(0, 1.02)
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.spines[["top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    handles = list(membership)
    if "mean_plddt" in table:
        right = ax.twinx()
        handles += right.plot(table["lam"], table["mean_plddt"], marker="s",
                              markersize=4, linewidth=1.8, linestyle="--",
                              color="#d62728", label="mean pLDDT")
        right.set_ylabel("Mean pLDDT", color="#d62728")
        right.set_ylim(0, 100)
        right.tick_params(axis="y", labelcolor="#d62728")
        right.spines[["top"]].set_visible(False)

    ax.legend(handles, [h.get_label() for h in handles],
              frameon=False, fontsize=8, loc="center right")

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", required=True)
    p.add_argument("--sequences", default="results/sequences")
    p.add_argument("--eval", default="results/eval")
    p.add_argument("--prefix", default="guided",
                   help="guided for classifier guidance, cfg for classifier-free")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    table = collect(args.family, ROOT / args.sequences, ROOT / args.eval, args.prefix)
    stem = f"guidance_{args.prefix}_{args.family}"
    out = Path(args.out) if args.out else ROOT / "results" / "figures" / f"{stem}.pdf"

    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out.parent / f"{stem}.csv", index=False)

    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    plot(table, args.family, out, "$w$" if args.prefix == "cfg" else "$\\lambda$")
    print(f"\nwrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
