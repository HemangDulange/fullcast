"""The speaker model: a small pretrained encoder with a line-by-character scoring head."""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from fullcast.speakers.evidence import FEATURES
from fullcast.speakers.windows import MARKERS, OTHER, PARA, QUOTE_CLOSE, QUOTE_OPEN, SLOTS, Vocab

ENCODER = "jhu-clsp/ettin-encoder-150m"  # MIT licence


def make_tokenizer(name: str = ENCODER):
    tok = AutoTokenizer.from_pretrained(name)
    tok.add_special_tokens({"additional_special_tokens": MARKERS})
    ids = tok.convert_tokens_to_ids
    vocab = Vocab(
        tok.cls_token_id, tok.sep_token_id, ids(QUOTE_OPEN), ids(QUOTE_CLOSE), ids(PARA), ids(OTHER),
        tuple(ids(f"[C{i}]") for i in range(SLOTS)),
    )  # fmt: skip

    def encode(texts: list[str]) -> list[list[int]]:
        return tok(texts, add_special_tokens=False)["input_ids"] if texts else []

    return tok, vocab, encode


class SpeakerModel(nn.Module):
    def __init__(self, name: str = ENCODER, vocab_size: int | None = None, width: int = 192):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, dtype=torch.float32, attn_implementation="sdpa")
        if vocab_size and vocab_size > self.encoder.get_input_embeddings().num_embeddings:
            self.encoder.resize_token_embeddings(vocab_size)
        hidden = self.encoder.config.hidden_size
        self.line = nn.Linear(hidden * 2, width)
        self.person = nn.Linear(hidden, width)
        self.score = nn.Sequential(
            nn.Linear(width * 3 + len(FEATURES), width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 1)
        )
        self.pair = nn.Sequential(nn.Linear(width * 3, width // 2), nn.GELU(), nn.Linear(width // 2, 2))

    def forward(self, input_ids, opens, closes, slots, features):
        """One window: (T,), (L,), (L,), (K,), (L, K, F) -> scores (L, K), same-speaker logits (L, 2).

        The two same-speaker logits compare a line with the line before it and the one before that.
        """
        h = self.encoder(
            input_ids=input_ids[None], attention_mask=torch.ones_like(input_ids[None])
        ).last_hidden_state[0]
        h = h.float()
        q = torch.tanh(self.line(torch.cat([h[opens], h[closes]], -1)))
        c = torch.tanh(self.person(h[slots]))
        n, k = q.shape[0], c.shape[0]
        qq, cc = q[:, None].expand(n, k, -1), c[None].expand(n, k, -1)
        scores = self.score(torch.cat([qq, cc, qq * cc, features], -1))[..., 0]
        back1 = torch.cat([q[:1], q[:-1]])[:n]
        back2 = torch.cat([q[:1], back1[:-1]])[:n]
        p1 = self.pair(torch.cat([q, back1, q * back1], -1))[:, 0]
        p2 = self.pair(torch.cat([q, back2, q * back2], -1))[:, 1]
        return scores, torch.stack([p1, p2], -1)
