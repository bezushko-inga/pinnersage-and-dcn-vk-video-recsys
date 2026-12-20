"""Нейросетевой ранжировщик DCN / DCNv2 для Задачи 3 ДЗ 3 (Лекция 7)."""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

import blocks


class DCNRanker(nn.Module):
    """Нейросетевой ранжировщик с параллельными Cross-веткой (DCN v1 / DCNv2) и Deep MLP.

    Поддерживает три варианта архитектуры (`arch`):
    - `"dcn_v2"`: Low-rank Cross Network (`blocks.dcn_v2_cross_layer`) + Deep MLP;
    - `"dcn_v1"`: Классический Cross Network (`blocks.dcn_cross_layer`) + Deep MLP;
    - `"mlp"`: только Deep MLP (удобно для абляции и сравнения на локальной валидации).
    """

    def __init__(
        self,
        dim: int,
        item_features: Dict[str, torch.Tensor],
        user_features: Dict[str, torch.Tensor],
        context_cardinalities: Dict[str, int],
        arch: str = "dcn_v2",
        cross_layers: int = 3,
        cross_rank: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        if arch not in ("dcn_v2", "dcn_v1", "mlp"):
            raise ValueError(
                f"Unsupported arch={arch!r}, expected 'dcn_v2', 'dcn_v1', or 'mlp'"
            )
        self.arch = arch
        self.dim = dim
        self.cross_layers = cross_layers

        # Регистрируем таблицы признаков как буферы — они автоматически едут на GPU вместе с моделью
        self.register_buffer("content", item_features["content"])
        self.register_buffer("author", item_features["author"])
        self.register_buffer(
            "duration", torch.log1p(item_features["duration"].clamp_min(0))
        )
        self.register_buffer(
            "pop_rank", torch.log1p(item_features["pop_rank"].clamp_min(0))
        )
        self.register_buffer("age", user_features["age"])
        self.register_buffer("gender", user_features["gender"])
        self.register_buffer("geo", user_features["geo"])

        content_dim = item_features["content"].shape[1]
        self.content_proj = nn.Linear(content_dim, dim)
        self.hist_proj = nn.Linear(content_dim, dim)
        self.author_emb = nn.Embedding(int(self.author.max().item()) + 2, 16)
        self.age_emb = nn.Embedding(int(self.age.max().item()) + 2, 8)
        self.gender_emb = nn.Embedding(int(self.gender.max().item()) + 2, 4)
        self.geo_emb = nn.Embedding(int(self.geo.max().item()) + 2, 8)
        self.place_emb = nn.Embedding(context_cardinalities["place"], 8)
        self.platform_emb = nn.Embedding(context_cardinalities["platform"], 4)
        self.agent_emb = nn.Embedding(context_cardinalities["agent"], 8)

        # item (dim + 16 + 2) + user (8 + 4 + 8) + context (8 + 4 + 8) + hist (dim) + interactions (2)
        raw_dim = (dim + 16 + 2) + (8 + 4 + 8) + (8 + 4 + 8) + dim + 2
        self.input_proj = nn.Sequential(nn.Linear(raw_dim, dim), nn.LayerNorm(dim))

        # Deep MLP ветка
        self.deep = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # TODO: инициализируйте параметры Cross-ветки (для dcn_v1 и dcn_v2) и выходную линейную голову.
        if arch == "dcn_v1":
            self.cross_w = nn.ParameterList(
                [nn.Parameter(torch.empty(dim)) for _ in range(cross_layers)]
            )

            self.cross_bias = nn.ParameterList(
                [nn.Parameter(torch.zeros(dim)) for _ in range(cross_layers)]
            )

            for w in self.cross_w:
                nn.init.normal_(w, std=0.01)

        elif arch == "dcn_v2":
            self.cross_u = nn.ParameterList(
                [
                    nn.Parameter(torch.empty(dim, cross_rank))
                    for _ in range(cross_layers)
                ]
            )

            self.cross_v = nn.ParameterList(
                [
                    nn.Parameter(torch.empty(cross_rank, dim))
                    for _ in range(cross_layers)
                ]
            )

            self.cross_bias = nn.ParameterList(
                [nn.Parameter(torch.zeros(dim)) for _ in range(cross_layers)]
            )

            for u, v in zip(self.cross_u, self.cross_v):
                nn.init.xavier_uniform_(u)
                nn.init.xavier_uniform_(v)

        self.head = nn.Linear(dim if arch == "mlp" else 2 * dim, 1)

    def _encode_features(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        item_ids = batch["item_id"]
        user_ids = batch["user_id"]
        hist_ids = batch["history"]
        mask = batch["mask"]

        item_content = self.content[item_ids]  # [B, C]
        hist_content = self.content[hist_ids]  # [B, L, C]
        mask_f = mask.unsqueeze(-1).to(hist_content.dtype)
        hist_len = mask.sum(dim=1, keepdim=True).to(hist_content.dtype)  # [B, 1]
        hist_mean = (hist_content * mask_f).sum(dim=1) / hist_len.clamp_min(
            1.0
        )  # [B, C]

        cos_sim = F.cosine_similarity(hist_mean, item_content, dim=-1).unsqueeze(-1)
        cos_sim = torch.where(hist_len > 0, cos_sim, torch.zeros_like(cos_sim))
        log_hist_len = torch.log1p(hist_len)

        item_vec = torch.cat(
            [
                self.content_proj(item_content),
                self.author_emb(self.author[item_ids]),
                self.duration[item_ids].unsqueeze(-1),
                self.pop_rank[item_ids].unsqueeze(-1),
            ],
            dim=-1,
        )
        user_vec = torch.cat(
            [
                self.age_emb(self.age[user_ids]),
                self.gender_emb(self.gender[user_ids]),
                self.geo_emb(self.geo[user_ids]),
            ],
            dim=-1,
        )
        ctx_vec = torch.cat(
            [
                self.place_emb(
                    batch["place"].clamp(0, self.place_emb.num_embeddings - 1)
                ),
                self.platform_emb(
                    batch["platform"].clamp(0, self.platform_emb.num_embeddings - 1)
                ),
                self.agent_emb(
                    batch["agent"].clamp(0, self.agent_emb.num_embeddings - 1)
                ),
            ],
            dim=-1,
        )
        hist_vec = self.hist_proj(hist_mean)
        raw = torch.cat(
            [item_vec, user_vec, ctx_vec, hist_vec, cos_sim, log_hist_len], dim=-1
        )
        return self.input_proj(raw)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Возвращает бинарные логиты формы [B].

        TODO: пропустите `x0 = self._encode_features(batch)` через Cross-ветку
        (`blocks.dcn_v2_cross_layer` или `blocks.dcn_cross_layer`) и Deep-ветку (`self.deep`),
        объедините их выходы и подайте в `self.head`.
        """
        x0 = self._encode_features(batch)

        deep_out = self.deep(x0)

        if self.arch == "mlp":
            return self.head(deep_out).squeeze(-1)

        xl = x0

        for i in range(self.cross_layers):
            if self.arch == "dcn_v1":
                xl = blocks.dcn_cross_layer(x0, xl, self.cross_w[i], self.cross_bias[i])
            elif self.arch == "dcn_v2":
                xl = blocks.dcn_v2_cross_layer(
                    x0, xl, self.cross_u[i], self.cross_v[i], self.cross_bias[i]
                )

        combined = torch.cat([xl, deep_out], dim=-1)
        return self.head(combined).squeeze(-1)
