"""Train a protein-family head on top of a frozen autoregressive model.

    uv run python train_classifier.py --checkpoint checkpoints/rnn.pt --epochs 20

The backbone is frozen, so only the head learns. The loss is taken at every
position of every sequence at once, which means the head is trained on all
prefix lengths -- the noisy predictor classifier guidance needs.
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import FAMILIES, ProteinDataset
from protgen.models import MODELS
from protgen.models.classifier import FamilyClassifier

ROOT = Path(__file__).resolve().parent
PAD = 0


def load_backbone(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    backbone = MODELS[checkpoint.get("model", "rnn")](**checkpoint["config"])
    backbone.load_state_dict(checkpoint["state_dict"])
    return backbone, checkpoint


def prefix_loss(logits, labels, x):
    """Cross entropy over every prefix of every sequence in the batch.

    logits: (B, L, C) -- logits[:, i] is the family given the prefix x[:, :i+1]
    labels: (B,)      -- the one true family per sequence
    x:      (B, L)    -- used only to find the padding
    """
    mask = x != PAD
    targets = labels.unsqueeze(1).expand_as(mask)
    return F.cross_entropy(logits[mask], targets[mask])


@torch.no_grad()
def evaluate(model, loader, device):
    """Accuracy over all prefixes, and over complete sequences only."""
    model.eval()
    prefix_correct = prefix_total = 0
    full_correct = full_total = 0
    loss_sum = 0.0

    for x, _, labels, lengths in loader:
        x, labels = x.to(device), labels.to(device)
        logits = model(x)

        mask = x != PAD
        targets = labels.unsqueeze(1).expand_as(mask)
        predicted = logits.argmax(dim=-1)

        prefix_correct += int((predicted[mask] == targets[mask]).sum())
        prefix_total += int(mask.sum())
        loss_sum += float(prefix_loss(logits, labels, x)) * int(mask.sum())

        last = lengths.to(device)
        final = predicted.gather(1, last.unsqueeze(1)).squeeze(1)
        full_correct += int((final == labels).sum())
        full_total += len(labels)

    model.train()
    return (loss_sum / prefix_total,
            prefix_correct / prefix_total,
            full_correct / full_total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/rnn.pt",
                   help="the frozen autoregressive model")
    p.add_argument("--name", default="classifier")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--unfreeze", action="store_true",
                   help="also fine-tune the backbone (phase 2 says to freeze it)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_set = ProteinDataset(ROOT / "data" / "train.csv")
    val_set = ProteinDataset(ROOT / "data" / "val.csv")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    backbone, backbone_checkpoint = load_backbone(args.checkpoint, device)
    model = FamilyClassifier(backbone, n_classes=len(FAMILIES),
                             dropout=args.dropout,
                             freeze=not args.unfreeze).to(device)

    trainable = [q for q in model.parameters() if q.requires_grad]
    print(f"backbone: {sum(q.numel() for q in backbone.parameters()):,} frozen parameters")
    print(f"head:     {sum(q.numel() for q in trainable):,} trainable parameters")

    optimizer = torch.optim.Adam(trainable, lr=args.lr)

    history, best_accuracy = [], 0.0
    checkpoint_dir = ROOT / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n_batches = 0.0, 0
        for x, _, labels, _ in train_loader:
            x, labels = x.to(device), labels.to(device)

            loss = prefix_loss(model(x), labels, x)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running += loss.item()
            n_batches += 1

        val_loss, prefix_accuracy, full_accuracy = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": running / n_batches,
                        "val_loss": val_loss, "val_prefix_accuracy": prefix_accuracy,
                        "val_full_accuracy": full_accuracy})
        print(f"epoch {epoch:3d} | train {running / n_batches:.4f} | val {val_loss:.4f} "
              f"| prefix acc {prefix_accuracy:.3f} | full acc {full_accuracy:.3f}")

        if prefix_accuracy > best_accuracy:
            best_accuracy = prefix_accuracy
            torch.save({"state_dict": model.state_dict(),
                        "config": model.config,
                        "backbone_model": backbone_checkpoint.get("model", "rnn"),
                        "backbone_config": backbone_checkpoint["config"],
                        "backbone_checkpoint": args.checkpoint,
                        "epoch": epoch,
                        "val_prefix_accuracy": prefix_accuracy,
                        "val_full_accuracy": full_accuracy,
                        "args": vars(args)},
                       checkpoint_dir / f"{args.name}.pt")

    history_dir = ROOT / "results" / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    (history_dir / f"{args.name}.json").write_text(json.dumps(history, indent=2))

    print(f"\nbest prefix accuracy {best_accuracy:.3f} "
          f"(a uniform guess over {len(FAMILIES)} families is {1 / len(FAMILIES):.3f})")
    print(f"checkpoint: checkpoints/{args.name}.pt")


if __name__ == "__main__":
    main()
