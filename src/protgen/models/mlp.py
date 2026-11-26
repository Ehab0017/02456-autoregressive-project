"""A fixed-context MLP language model (Bengio et al., 2003)."""

import torch.nn as nn
import torch.nn.functional as F

from protgen.data import total_tokens


class MLP(nn.Module):
    """forward(x) with x of shape (B, L) -> logits (B, L, vocab_size),
    where logits[:, i] scores the token that follows x[:, i]."""

    def __init__(self, vocab_size=len(total_tokens), context=3,
                 emb_dim=32, hidden=256, n_layers=2,
                 dropout=0.1, pad_idx=0):

        super().__init__()

        self.vocab_size = vocab_size
        self.context = context
        self.pad_idx = pad_idx
        self.emb_dim = emb_dim
        self.hidden = hidden
        self.n_layers = n_layers
        self.dropout = dropout

        # Convert tokens into embeddings
        self.embedding = nn.Embedding(
            vocab_size, emb_dim, padding_idx=pad_idx
        )

        # Build the MLP
        layers = []
        input_size = context * emb_dim

        for _ in range(n_layers):
            layers.append(nn.Linear(input_size, hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_size = hidden

        layers.append(nn.Linear(input_size, vocab_size))

        self.net = nn.Sequential(*layers)

    def forward(self, x):

        # Add padding on the left so position 0 also has a full window
        x = F.pad(x, (self.context - 1, 0), value=self.pad_idx)

        # Create sliding context windows: (B, L, context)
        x = x.unfold(1, self.context, 1)

        # Convert tokens to embeddings and concatenate them
        x = self.embedding(x)
        x = x.flatten(start_dim=-2)

        # Predict next-token logits
        return self.net(x)

    @property
    def config(self):
        """Everything __init__ needs, so a checkpoint can rebuild the model."""
        return {
            "vocab_size": self.vocab_size,
            "context": self.context,
            "emb_dim": self.emb_dim,
            "hidden": self.hidden,
            "n_layers": self.n_layers,
            "dropout": self.dropout,
            "pad_idx": self.pad_idx,
        }
