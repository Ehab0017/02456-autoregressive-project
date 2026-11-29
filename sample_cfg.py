"""Classifier-free guided sampling towards one protein family.

    uv run python sample_cfg.py --family HU --w 0 1 2 3 5 10 --num 256

The conditional model is run twice at every step, once with the family and
once with the null label, and the two are extrapolated:

    logits = logits_uncond + w * (logits_cond - logits_uncond)

w = 0 is unconditional sampling and w = 1 is plain conditional sampling, so
both baselines fall out of the same sweep. Samples are scored with the phase
2 family head, so the two guidance methods are measured the same way.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from protgen.data import AA, FAMILIES, special_tokens, total_tokens
from protgen.models import MODELS
from protgen.models.classifier import FamilyClassifier

ROOT = Path(__file__).resolve().parent

VOCAB = {token: index for index, token in enumerate(total_tokens)}
PAD, BOS, EOS = VOCAB["<PAD>"], VOCAB["<BOS>"], VOCAB["<EOS>"]
FORBIDDEN = [VOCAB[token] for token in special_tokens if token != "<EOS>"]

IDX_TO_TOKEN = {index: token for token, index in VOCAB.items()}
RESIDUES = set(AA)


def decode(tokens):
    return "".join(IDX_TO_TOKEN[int(t)] for t in tokens
                   if IDX_TO_TOKEN.get(int(t)) in RESIDUES)


def load_conditional(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = MODELS[checkpoint.get("model", "crnn")](**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def load_classifier(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    backbone = MODELS[checkpoint["backbone_model"]](**checkpoint["backbone_config"])
    model = FamilyClassifier(backbone, **checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


@torch.no_grad()
def cfg_sample(model, target, w, num, temperature, max_length, device,
               batch_size=128):
    """Sample `num` sequences, extrapolating away from the unconditional model.

    The conditional and unconditional passes are stacked into one batch of
    2n, so each step is a single GRU call.
    """
    sequences = []

    while len(sequences) < num:
        n = min(batch_size, num - len(sequences))

        labels = torch.cat([
            torch.full((n,), target, dtype=torch.long, device=device),
            torch.full((n,), model.null_label, dtype=torch.long, device=device),
        ])
        tokens = torch.full((2 * n, 1), BOS, dtype=torch.long, device=device)
        features, state = model.features(tokens, labels)
        generated = tokens[:n]
        finished = torch.zeros(n, dtype=torch.bool, device=device)

        for _ in range(max_length):
            logits = model.head(features[:, -1])
            conditional, unconditional = logits[:n], logits[n:]
            guided = unconditional + w * (conditional - unconditional)

            guided[:, FORBIDDEN] = float("-inf")
            probabilities = torch.softmax(guided / temperature, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            next_token[finished] = PAD

            generated = torch.cat([generated, next_token], dim=1)
            finished |= next_token.squeeze(1) == EOS
            if bool(finished.all()):
                break

            features, state = model.features(
                next_token.repeat(2, 1), labels, state
            )

        sequences.extend(decode(row) for row in generated.cpu())

    return sequences


@torch.no_grad()
def predict_family(classifier, sequences, device, batch_size=256):
    """The phase 2 head's call on each finished sequence, at the last residue."""
    predictions = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        width = max(len(s) for s in batch) + 1
        x = torch.zeros(len(batch), width, dtype=torch.long, device=device)
        x[:, 0] = BOS
        for row, sequence in enumerate(batch):
            x[row, 1:len(sequence) + 1] = torch.tensor(
                [VOCAB[residue] for residue in sequence], device=device
            )
        lengths = torch.tensor([len(s) for s in batch], device=device).clamp(min=1)
        predicted = classifier(x).argmax(dim=-1)
        predictions.extend(
            predicted.gather(1, lengths.unsqueeze(1)).squeeze(1).cpu().tolist()
        )
    return [FAMILIES[index] for index in predictions]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/crnn.pt")
    p.add_argument("--classifier", default="checkpoints/classifier.pt")
    p.add_argument("--family", default=FAMILIES[0], choices=list(FAMILIES))
    p.add_argument("--w", type=float, nargs="+", default=[0.0, 1.0, 2.0, 3.0, 5.0, 10.0],
                   help="guidance weights to sweep")
    p.add_argument("--num", type=int, default=256, help="sequences per weight")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-length", type=int, default=127)
    p.add_argument("--min-length", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_conditional(args.checkpoint, device)
    classifier, _ = load_classifier(args.classifier, device)
    target = FAMILIES.index(args.family)
    print(f"loaded {args.checkpoint} (epoch {checkpoint.get('epoch', '?')}, "
          f"val loss {checkpoint.get('val_loss', float('nan')):.4f})")
    print(f"target family: {args.family}\n")

    out_dir = ROOT / "results" / "sequences"
    out_dir.mkdir(parents=True, exist_ok=True)

    for w in args.w:
        torch.manual_seed(args.seed)
        sequences = cfg_sample(model, target, w, args.num, args.temperature,
                               args.max_length, device, args.batch_size)
        kept = [s for s in sequences if len(s) >= args.min_length]
        predicted = predict_family(classifier, kept, device)

        hits = sum(name == args.family for name in predicted) / max(len(kept), 1)
        mean_length = sum(len(s) for s in kept) / max(len(kept), 1)
        print(f"w={w:<5g} {len(kept):4d} sequences | mean length {mean_length:5.1f} "
              f"| predicted {args.family}: {hits:.3f}")

        name = f"cfg_{args.family}_lam{w:g}".replace(".", "p")
        pd.DataFrame({"sequence": kept,
                      "temperature": args.temperature,
                      "lam": w,
                      "target_family": args.family,
                      "predicted_family": predicted}).to_csv(
            out_dir / f"{name}.csv", index=False)
        print(f"        wrote results/sequences/{name}.csv")


if __name__ == "__main__":
    main()
