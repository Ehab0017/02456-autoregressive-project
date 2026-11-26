from protgen.models.mlp import MLP

# Every architecture you add later goes in here, so `--model rnn` works in
# train.py without touching anything else.
MODELS = {"mlp": MLP}

__all__ = ["MLP", "MODELS"]
