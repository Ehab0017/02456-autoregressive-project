"""Train an autoregressive model on the protein dataset.

    uv run python train.py --model mlp --epochs 30 --batch-size 128

Writes checkpoints/<name>.pt (weights + the config needed to rebuild the model)
and results/history/<name>.json (loss per epoch, for the report figure).
"""

import argparse
import inspect
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import FAMILIES, IGNORE_INDEX, ProteinDataset
from protgen.models import MODELS

ROOT = Path(__file__).resolve().parent


def loss_fn(logits, targets):
    """Next-token cross entropy.

    logits: (B, L, V) -- logits[:, i] scores the token that follows x[:, i]
    targets: (B, L)    -- x_shifted, which is IGNORE_INDEX past the end of the
                          sequence so padding contributes nothing to the loss.
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def forward(model, x, labels):
    """Conditional models also take the family label; unconditional ones do not."""
    if getattr(model, "conditional", False):
        return model(x, labels)
    return model(x)


@torch.no_grad()
def evaluate(model, loader, device):
    """Mean loss per *token*, not per batch.

    Averaging over batches would let a batch of short sequences count as much
    as a batch of long ones, so the number would not be a perplexity.
    """
    model.eval()
    total, n_tokens = 0.0, 0
    for x, x_shifted, labels, _ in loader:
        x, x_shifted = x.to(device), x_shifted.to(device)
        logits = forward(model, x, labels.to(device))
        count = int((x_shifted != IGNORE_INDEX).sum())
        total += loss_fn(logits, x_shifted).item() * count
        n_tokens += count
    model.train()
    return total / n_tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="mlp", choices=sorted(MODELS))
    p.add_argument("--name", default=None, help="checkpoint name (default: --model)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    # model hyperparameters
    p.add_argument("--context", type=int, default=3)
    p.add_argument("--emb-dim", type=int, default=32)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--label-dropout", type=float, default=0.1,
                   help="chance of hiding the family label (conditional models only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    args = p.parse_args()

    name = args.name or args.model
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_set = ProteinDataset(ROOT / "data" / "train.csv")
    val_set = ProteinDataset(ROOT / "data" / "val.csv")
    print(train_set)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    # Only pass the hyperparameters this architecture actually takes, so one
    # argument list can serve models with different __init__ signatures.
    wanted = dict(vocab_size=train_set.vocab_size, context=args.context,
                  emb_dim=args.emb_dim, hidden=args.hidden,
                  n_layers=args.n_layers, dropout=args.dropout,
                  n_classes=len(FAMILIES), label_dropout=args.label_dropout)
    accepted = inspect.signature(MODELS[args.model]).parameters
    model = MODELS[args.model](
        **{k: v for k, v in wanted.items() if k in accepted}
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{args.model}: {n_params:,} trainable parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)

    history, best_val = [], float("inf")
    checkpoint_dir = ROOT / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n_tokens = 0.0, 0
        for x, x_shifted, labels, _ in train_loader:
            x, x_shifted = x.to(device), x_shifted.to(device)

            loss = loss_fn(forward(model, x, labels.to(device)), x_shifted)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            count = int((x_shifted != IGNORE_INDEX).sum())
            running += loss.item() * count
            n_tokens += count

        train_loss = running / n_tokens
        val_loss = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_perplexity": math.exp(val_loss)})
        print(f"epoch {epoch:3d} | train {train_loss:.4f} | "
              f"val {val_loss:.4f} | val ppl {math.exp(val_loss):6.3f}")

        # Keep the weights from the best epoch, not the last one.
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"state_dict": model.state_dict(),
                        "config": model.config,
                        "model": args.model,
                        "epoch": epoch,
                        "val_loss": val_loss,
                        "args": vars(args)},
                       checkpoint_dir / f"{name}.pt")

    history_dir = ROOT / "results" / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    (history_dir / f"{name}.json").write_text(json.dumps(history, indent=2))

    print(f"\nbest val loss {best_val:.4f} (perplexity {math.exp(best_val):.3f})")
    print(f"checkpoint: checkpoints/{name}.pt")
    print(f"history:    results/history/{name}.json")


if __name__ == "__main__":
    main()
