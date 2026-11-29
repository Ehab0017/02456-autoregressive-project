"""How much of a protein does the family head need to see?

    uv run python eval_classifier.py --checkpoint checkpoints/classifier.pt

Writes results/eval/classifier/accuracy_by_prefix.csv and the matching figure.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from protgen.data import FAMILIES, ProteinDataset
from protgen.models import MODELS
from protgen.models.classifier import FamilyClassifier

ROOT = Path(__file__).resolve().parent


def load_classifier(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    backbone = MODELS[checkpoint["backbone_model"]](**checkpoint["backbone_config"])
    model = FamilyClassifier(backbone, **checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


@torch.no_grad()
def accuracy_by_prefix(model, loader, fractions, device):
    """Accuracy when only the first `fraction` of each sequence is visible."""
    hits = {f: [] for f in fractions}
    per_family = {f: {family: [] for family in FAMILIES} for f in fractions}

    for x, _, labels, lengths in loader:
        x, labels = x.to(device), labels.to(device)
        predicted = model(x).argmax(dim=-1)

        for fraction in fractions:
            position = torch.clamp((lengths.to(device) * fraction).round().long(), min=1)
            correct = predicted.gather(1, position.unsqueeze(1)).squeeze(1) == labels
            hits[fraction].append(correct.cpu())
            for index, family in enumerate(FAMILIES):
                selected = labels == index
                if bool(selected.any()):
                    per_family[fraction][family].append(correct[selected].cpu())

    rows = []
    for fraction in fractions:
        overall = torch.cat(hits[fraction]).float().mean().item()
        row = {"prefix_fraction": fraction, "accuracy": overall}
        for family in FAMILIES:
            parts = per_family[fraction][family]
            row[f"accuracy_{family}"] = torch.cat(parts).float().mean().item()
        rows.append(row)
    return pd.DataFrame(rows)


def plot(table, out, baseline):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))

    for family in FAMILIES:
        ax.plot(table["prefix_fraction"] * 100, table[f"accuracy_{family}"],
                linewidth=1.2, alpha=0.75, label=family)
    ax.plot(table["prefix_fraction"] * 100, table["accuracy"],
            linewidth=2.2, color="0.15", label="all families")

    ax.axhline(baseline, color="0.55", linewidth=1, linestyle=":", zorder=1)
    ax.annotate(f"uniform guess ({baseline:.2f})", xy=(0.015, baseline),
                xycoords=("axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", fontsize=7.5, ha="left", color="0.4")

    ax.set_xlabel("Share of the sequence seen (%)")
    ax.set_ylabel("Family accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(table["prefix_fraction"].min() * 100, 100)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/classifier.pt")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--out", default="results/eval/classifier")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_classifier(args.checkpoint, device)
    print(f"loaded {args.checkpoint} (epoch {checkpoint.get('epoch', '?')})")

    dataset = ProteinDataset(ROOT / "data" / f"{args.split}.csv")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    fractions = [round(f, 2) for f in np.arange(0.05, 1.001, 0.05)]
    table = accuracy_by_prefix(model, loader, fractions, device)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "accuracy_by_prefix.csv", index=False)
    plot(table, out_dir / "accuracy_by_prefix.pdf", 1 / len(FAMILIES))

    print(f"\n{args.split} split, {len(dataset)} sequences")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {out_dir}/accuracy_by_prefix.csv and .pdf/.png")


if __name__ == "__main__":
    main()
