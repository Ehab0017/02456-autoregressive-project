"""A family-conditioned GRU, trained with label dropout for classifier-free guidance."""

import torch
import torch.nn as nn

from protgen.data import FAMILIES, total_tokens


class ConditionalRNN(nn.Module):
    """forward(x, labels) with x of shape (B, L) and labels of shape (B,)
    -> logits (B, L, vocab_size), where logits[:, i] scores the token that
    follows x[:, i].

    The family is added to every token embedding. During training the label
    is replaced by a null label with probability `label_dropout`, so one
    network learns both p(x | y) and the unconditional p(x) that
    classifier-free guidance extrapolates between.
    """

    conditional = True

    def __init__(self, vocab_size=len(total_tokens), n_classes=len(FAMILIES),
                 emb_dim=64, hidden=256, n_layers=2, dropout=0.1,
                 label_dropout=0.1, pad_idx=0):

        super().__init__()

        self.vocab_size = vocab_size
        self.n_classes = n_classes
        self.emb_dim = emb_dim
        self.hidden = hidden
        self.n_layers = n_layers
        self.dropout = dropout
        self.label_dropout = label_dropout
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            vocab_size, emb_dim, padding_idx=pad_idx
        )
        self.label_embedding = nn.Embedding(n_classes + 1, emb_dim)

        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
        )

        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, vocab_size)

    @property
    def null_label(self):
        """The index that means "no family given"."""
        return self.n_classes

    def drop_labels(self, labels):
        if self.training and self.label_dropout > 0:
            dropped = torch.rand(labels.shape, device=labels.device) < self.label_dropout
            labels = labels.masked_fill(dropped, self.null_label)
        return labels

    def features(self, x, labels, state=None):
        """x: (B, L), labels: (B,) -> features (B, L, hidden) and the GRU state."""
        tokens = self.embedding(x)
        family = self.label_embedding(self.drop_labels(labels)).unsqueeze(1)
        return self.gru(tokens + family, state)

    def forward(self, x, labels, state=None):

        x, _ = self.features(x, labels, state)
        x = self.drop(x)

        return self.head(x)

    @property
    def config(self):
        """Everything __init__ needs, so a checkpoint can rebuild the model."""
        return {
            "vocab_size": self.vocab_size,
            "n_classes": self.n_classes,
            "emb_dim": self.emb_dim,
            "hidden": self.hidden,
            "n_layers": self.n_layers,
            "dropout": self.dropout,
            "label_dropout": self.label_dropout,
            "pad_idx": self.pad_idx,
        }
