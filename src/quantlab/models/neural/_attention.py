"""One layer of a transformer, with its normalisation before each part instead of after it."""

from torch import Tensor, nn
from torch.nn import functional


class Attention(nn.Module):
    """Every token asks the ones that it may read, and then goes on its own through a small dense network."""

    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.first, self.second = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ask = nn.Linear(width, 3 * width)
        self.join = nn.Linear(width, width)
        self.dense = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, width)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: Tensor, readable: Tensor | None = None) -> Tensor:
        """`tokens` is [B, K, width], and `readable` says which columns each row may read, [B, 1, K, K]."""
        asked = self.ask(self.first(tokens)).unflatten(-1, (3, self.heads, -1))
        question, key, value = asked.permute(2, 0, 3, 1, 4)
        told = functional.scaled_dot_product_attention(
            question, key, value, readable, self.dropout if self.training else 0.0
        )
        tokens = tokens + self.drop(self.join(told.transpose(1, 2).flatten(2)))
        return tokens + self.drop(self.dense(self.second(tokens)))
