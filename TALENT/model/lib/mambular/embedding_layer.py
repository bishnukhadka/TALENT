import torch
import torch.nn as nn

from .embedding_tree import NeuralEmbeddingTree
from .plr_layer import PeriodicEmbeddings

import torch
import torch.nn as nn

class EmbeddingLayer(nn.Module):
    def __init__(
        self,
        n_num_features: int,
        categories_list: list[int],
        d_model: int = 128,
        embedding_type: str = "linear",
        embedding_bias: bool = False,
        embedding_activation: nn.Module = nn.Identity(),
        use_cls: bool = False,
        cls_position: int = 0,
        embedding_dropout: float = 0.0,
        layer_norm_after_embedding: bool = False,
        embedding_projection: bool = True,
        n_frequencies: int = 48,
        frequency_init_scale: float = 0.01,
        plr_lite: bool = False,
    ):
        super().__init__()

        self.d_model = d_model
        self.embedding_activation = embedding_activation
        self.layer_norm_after_embedding = layer_norm_after_embedding
        self.embedding_projection = embedding_projection
        self.use_cls = use_cls
        self.cls_position = cls_position
        self.embedding_type = embedding_type
        self.embedding_bias = embedding_bias
        self.n_frequencies = n_frequencies
        self.frequency_init_scale = frequency_init_scale
        self.plr_lite = plr_lite

        if embedding_dropout > 0.0:
            self.embedding_dropout = nn.Dropout(embedding_dropout)
        else:
            self.embedding_dropout = None

        self.n_num_features = n_num_features
        self.num_categorical_features = len(categories_list)
        self.seq_len = self.n_num_features + self.num_categorical_features

        # --- Numerical Embeddings ---
        if self.embedding_type == "linear":
            self.num_embeddings = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(1, self.d_model, bias=self.embedding_bias),
                    self.embedding_activation,
                )
                for _ in range(self.n_num_features)
            ])
        elif self.embedding_type == "ndt":
            self.num_embeddings = nn.ModuleList([
                NeuralEmbeddingTree(1, self.d_model)
                for _ in range(self.n_num_features)
            ])
        elif self.embedding_type == "plr":
            self.num_embeddings = PeriodicEmbeddings(
                n_features=self.n_num_features,
                d_embedding=self.d_model,
                n_frequencies=self.n_frequencies,
                frequency_init_scale=self.frequency_init_scale,
                activation=True,
                lite=self.plr_lite,
            )
        else:
            raise ValueError(f"Unsupported embedding_type: {self.embedding_type}")

        # --- Categorical Embeddings ---
        self.cat_embeddings = nn.ModuleList([
            nn.Sequential(
                nn.Embedding(num_categories + 1, self.d_model),
                self.embedding_activation,
            )
            for num_categories in categories_list
        ])

        if self.use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_model))

        if self.layer_norm_after_embedding:
            self.embedding_norm = nn.LayerNorm(self.d_model)

    def forward(self, num_features: torch.Tensor, cat_features: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        num_features : Tensor (B, N, D)
        cat_features : Tensor (B, C, D)

        Returns
        -------
        Tensor: (B, seq_len [+1 if CLS], d_model)
        """
        B = num_features.size(0) if num_features is not None else cat_features.size(0)
        num_embeddings, cat_embeddings = None, None

        # CLS token
        if self.use_cls:
            cls_tokens = self.cls_token.expand(B, 1, self.d_model)

        # --- Categorical ---
        if cat_features is not None:
            cat_outs = []
            for i, emb in enumerate(self.cat_embeddings):
                feat = cat_features[:, i]
                feat = feat.view(-1).long()  # robust handling
                cat_outs.append(emb(feat))
            cat_embeddings = torch.stack(cat_outs, dim=1)

            if self.layer_norm_after_embedding:
                cat_embeddings = self.embedding_norm(cat_embeddings)

        # --- Numerical ---
        if num_features is not None:
            if self.embedding_type == "plr":
                num_embeddings = self.num_embeddings(num_features)
            else:
                num_outs = []
                for i, emb in enumerate(self.num_embeddings):
                    feat = num_features[:, i]
                    if feat.dim() == 1:
                        feat = feat.unsqueeze(-1)
                    num_outs.append(emb(feat))
                num_embeddings = torch.stack(num_outs, dim=1)

            if self.layer_norm_after_embedding:
                num_embeddings = self.embedding_norm(num_embeddings)

        # --- Combine ---
        if num_embeddings is not None and cat_embeddings is not None:
            x = torch.cat([num_embeddings, cat_embeddings], dim=1)
        elif num_embeddings is not None:
            x = num_embeddings
        elif cat_embeddings is not None:
            x = cat_embeddings
        else:
            raise ValueError("No features provided!")

        # CLS token
        if self.use_cls:
            if self.cls_position == 0:
                x = torch.cat([cls_tokens, x], dim=1)
            elif self.cls_position == 1:
                x = torch.cat([x, cls_tokens], dim=1)
            else:
                raise ValueError("cls_position must be 0 or 1")

        if self.embedding_dropout:
            x = self.embedding_dropout(x)

        return x

class OneHotEncoding(nn.Module):
    def __init__(self, num_categories):
        super().__init__()
        self.num_categories = num_categories

    def forward(self, x):
        return torch.nn.functional.one_hot(x, num_classes=self.num_categories).float()