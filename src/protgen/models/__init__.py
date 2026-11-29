from protgen.models.mlp import MLP
from protgen.models.rnn import RNN
from protgen.models.crnn import ConditionalRNN

MODELS = {"mlp": MLP, "rnn": RNN, "crnn": ConditionalRNN}

__all__ = ["MLP", "RNN", "ConditionalRNN", "MODELS"]
