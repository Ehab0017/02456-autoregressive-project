"""A protein-family head on top of a frozen autoregressive backbone."""

import torch.nn as nn

from protgen.data import FAMILIES


class FamilyClassifier(nn.Module):
    """forward(x) with x of shape (B, L) -> logits (B, L, n_classes),
    where logits[:, i] scores the family given only the prefix x[:, :i+1].

    Scoring every prefix is what makes this a noisy predictor: guidance has
    to judge a sequence while it is still being written.
    """

    def __init__(self, backbone, n_classes=len(FAMILIES), dropout=0.1, freeze=True):

        super().__init__()

        self.backbone = backbone
        self.n_classes = n_classes
        self.dropout = dropout
        self.freeze = freeze

        if freeze:
            for parameter in backbone.parameters():
                parameter.requires_grad = False

        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(backbone.hidden, n_classes)

    def train(self, mode=True):
        """Keep a frozen backbone in eval mode, so its dropout stays off."""
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def features(self, x, state=None):
        return self.backbone.features(x, state)

    def forward(self, x, state=None):

        x, _ = self.features(x, state)
        x = self.drop(x)

        return self.head(x)

    @property
    def config(self):
        """Everything __init__ needs besides the backbone itself."""
        return {
            "n_classes": self.n_classes,
            "dropout": self.dropout,
            "freeze": self.freeze,
        }
