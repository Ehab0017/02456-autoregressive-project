"""A recurrent language model with a GRU over the whole prefix."""

import torch.nn as nn

from protgen.data import total_tokens


class RNN(nn.Module):
    """forward(x) with x of shape (B, L) -> logits (B, L, vocab_size),
    where logits[:, i] scores the token that follows x[:, i]."""

    def __init__(self, vocab_size=len(total_tokens), emb_dim=64,
                 hidden=256, n_layers=2, dropout=0.1, pad_idx=0):

        super().__init__()

        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden = hidden
        self.n_layers = n_layers
        self.dropout = dropout
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            vocab_size, emb_dim, padding_idx=pad_idx
        )

        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
        )

        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, vocab_size)

    def features(self, x, state=None):
        """x: (B, L) -> features (B, L, hidden), and the GRU state after x.

        features[:, i] summarises the whole prefix x[:, :i+1]. Passing the
        returned state back in continues the same sequence, which is what
        step-by-step sampling needs.
        """
        x = self.embedding(x)
        return self.gru(x, state)

    def forward(self, x, state=None):

        x, _ = self.features(x, state)
        x = self.drop(x)

        return self.head(x)

    @property
    def config(self):
        """Everything __init__ needs, so a checkpoint can rebuild the model."""
        return {
            "vocab_size": self.vocab_size,
            "emb_dim": self.emb_dim,
            "hidden": self.hidden,
            "n_layers": self.n_layers,
            "dropout": self.dropout,
            "pad_idx": self.pad_idx,
        }
