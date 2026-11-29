"""Classifier-guided sampling towards one protein family.

    uv run python sample_guided.py --family HU --lam 0 1 3 5 --num 256

At every step the next-token distribution is tilted by the family head:

    log p_guided(x_i | x_<i)  =  log p(x_i | x_<i)  +  lam * log p(y | x_<=i)

lam = 0 is ordinary unguided sampling, so it doubles as the control run.
One CSV per lam is written to results/sequences/, ready for eval/eval.py.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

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


def load_classifier(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    backbone = MODELS[checkpoint["backbone_model"]](**checkpoint["backbone_config"])
    model = FamilyClassifier(backbone, **checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


@torch.no_grad()
def guided_sample(model, target, lam, num, temperature, max_length, device,
                  batch_size=128):
    """Sample `num` sequences, tilting each step towards family `target`."""
    backbone = model.backbone
    vocab_size = backbone.vocab_size
    sequences = []

    while len(sequences) < num:
        n = min(batch_size, num - len(sequences))

        tokens = torch.full((n, 1), BOS, dtype=torch.long, device=device)
        features, state = backbone.features(tokens)
        generated = tokens
        finished = torch.zeros(n, dtype=torch.bool, device=device)

        for _ in range(max_length):
            next_token_logits = backbone.head(features[:, -1])

            if lam != 0:
                candidates = (torch.arange(vocab_size, device=device)
                              .repeat(n).unsqueeze(1))
                candidate_features, candidate_state = backbone.features(
                    candidates, state.repeat_interleave(vocab_size, dim=1)
                )
                family_logits = model.head(candidate_features[:, -1])
                target_logp = (F.log_softmax(family_logits, dim=-1)[:, target]
                               .view(n, vocab_size))
                next_token_logits = next_token_logits + lam * target_logp

            next_token_logits[:, FORBIDDEN] = float("-inf")
            probabilities = torch.softmax(next_token_logits / temperature, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            next_token[finished] = PAD

            if lam != 0:
                chosen = (torch.arange(n, device=device) * vocab_size
                          + next_token.squeeze(1))
                features = candidate_features[chosen]
                state = candidate_state[:, chosen]
            else:
                features, state = backbone.features(next_token, state)

            generated = torch.cat([generated, next_token], dim=1)
            finished |= next_token.squeeze(1) == EOS
            if bool(finished.all()):
                break

        sequences.extend(decode(row) for row in generated.cpu())

    return sequences


@torch.no_grad()
def predict_family(model, sequences, device, batch_size=256):
    """The head's own call on each finished sequence, read at the last residue."""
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
        predicted = model(x).argmax(dim=-1)
        predictions.extend(
            predicted.gather(1, lengths.unsqueeze(1)).squeeze(1).cpu().tolist()
        )
    return [FAMILIES[index] for index in predictions]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/classifier.pt")
    p.add_argument("--family", default=FAMILIES[0], choices=list(FAMILIES))
    p.add_argument("--lam", type=float, nargs="+", default=[0.0, 1.0, 3.0, 5.0],
                   help="guidance strengths to sweep")
    p.add_argument("--num", type=int, default=256, help="sequences per lam")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-length", type=int, default=127)
    p.add_argument("--min-length", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_classifier(args.checkpoint, device)
    target = FAMILIES.index(args.family)
    print(f"loaded {args.checkpoint} (epoch {checkpoint.get('epoch', '?')}, "
          f"prefix accuracy {checkpoint.get('val_prefix_accuracy', float('nan')):.3f})")
    print(f"target family: {args.family}\n")

    out_dir = ROOT / "results" / "sequences"
    out_dir.mkdir(parents=True, exist_ok=True)

    for lam in args.lam:
        torch.manual_seed(args.seed)
        sequences = guided_sample(model, target, lam, args.num, args.temperature,
                                  args.max_length, device, args.batch_size)
        kept = [s for s in sequences if len(s) >= args.min_length]
        predicted = predict_family(model, kept, device)

        hits = sum(name == args.family for name in predicted) / max(len(kept), 1)
        mean_length = sum(len(s) for s in kept) / max(len(kept), 1)
        print(f"lam={lam:<5g} {len(kept):4d} sequences | mean length {mean_length:5.1f} "
              f"| predicted {args.family}: {hits:.3f}")

        name = f"guided_{args.family}_lam{lam:g}".replace(".", "p")
        pd.DataFrame({"sequence": kept,
                      "temperature": args.temperature,
                      "lam": lam,
                      "target_family": args.family,
                      "predicted_family": predicted}).to_csv(
            out_dir / f"{name}.csv", index=False)
        print(f"          wrote results/sequences/{name}.csv")


if __name__ == "__main__":
    main()
