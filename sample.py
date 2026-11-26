"""Sample sequences from a trained autoregressive model.

    uv run python sample.py --checkpoint checkpoints/mlp.pt --num 256 \
        --temperature 0.8 1.0 1.2

Writes results/sequences/<name>.csv with a `sequence` column (all eval/ needs)
plus a `temperature` column so the sets can be told apart afterwards.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from protgen.data import AA, special_tokens, total_tokens
from protgen.models import MODELS

ROOT = Path(__file__).resolve().parent

VOCAB = {token: index for index, token in enumerate(total_tokens)}
PAD, BOS, EOS = VOCAB["<PAD>"], VOCAB["<BOS>"], VOCAB["<EOS>"]
# Indices the model is not allowed to emit mid-sequence: the residues and <EOS>
# are the only legal continuations.
FORBIDDEN = [VOCAB[token] for token in special_tokens if token != "<EOS>"]

IDX_TO_TOKEN = {index: token for token, index in VOCAB.items()}
RESIDUES = set(AA)


def decode(tokens):
    """Token ids -> residue string. <BOS>/<EOS>/<PAD> are dropped."""
    return "".join(IDX_TO_TOKEN[int(t)] for t in tokens
                   if IDX_TO_TOKEN.get(int(t)) in RESIDUES)


@torch.no_grad()
def sample(model, num, temperature, max_length, device, batch_size=256):
    """Generate `num` sequences by sampling one token at a time."""
    model.eval()
    sequences = []

    while len(sequences) < num:
        n = min(batch_size, num - len(sequences))
        # Every sequence starts from <BOS>, exactly as the dataset encodes it.
        x = torch.full((n, 1), BOS, dtype=torch.long, device=device)
        finished = torch.zeros(n, dtype=torch.bool, device=device)

        for _ in range(max_length):
            # logits[:, -1] scores the token that follows the last one we have.
            logits = model(x)[:, -1, :]
            logits[:, FORBIDDEN] = float("-inf")
            probs = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Once a sequence has emitted <EOS>, keep padding it so the batch
            # stays rectangular; decode() drops the padding again.
            next_token[finished] = PAD
            x = torch.cat([x, next_token], dim=1)
            finished |= next_token.squeeze(1) == EOS
            if bool(finished.all()):
                break

        sequences.extend(decode(row) for row in x.cpu())

    return sequences


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num", type=int, default=256, help="sequences per temperature")
    p.add_argument("--temperature", type=float, nargs="+", default=[1.0])
    p.add_argument("--max-length", type=int, default=127)
    p.add_argument("--min-length", type=int, default=1,
                   help="drop sequences shorter than this")
    p.add_argument("--out", default=None, help="output CSV (default: from checkpoint name)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = MODELS[checkpoint.get("model", "mlp")](**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    print(f"loaded {args.checkpoint} (epoch {checkpoint.get('epoch', '?')}, "
          f"val loss {checkpoint.get('val_loss', float('nan')):.4f})")

    rows = []
    for temperature in args.temperature:
        sequences = sample(model, args.num, temperature, args.max_length, device)
        kept = [s for s in sequences if len(s) >= args.min_length]
        lengths = [len(s) for s in kept]
        print(f"T={temperature}: {len(kept)}/{len(sequences)} kept, "
              f"mean length {sum(lengths) / max(len(lengths), 1):.1f}")
        rows.extend({"sequence": s, "temperature": temperature} for s in kept)

    name = Path(args.checkpoint).stem
    out = Path(args.out) if args.out else ROOT / "results" / "sequences" / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} sequences to {out}")


if __name__ == "__main__":
    main()
