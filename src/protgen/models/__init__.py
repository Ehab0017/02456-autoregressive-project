from protgen.models.mlp import MLP
from protgen.models.rnn import RNN

MODELS = {"mlp": MLP, "rnn": RNN}

__all__ = ["MLP", "RNN", "MODELS"]
