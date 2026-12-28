import math

import torch
from torch import nn

from .encoder import AntEncoder


class PositionalEncoding(nn.Module):
    """正弦余弦位置编码(固定, 不可学习)"""

    def __init__(self, d_model: int, max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # 构造 PE 矩阵 [max_seq_len, d_model]
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(
            1
        )  # [T, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )  # [D/2]

        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维
        pe = pe.unsqueeze(0)  # [1, T, D]
        self.register_buffer("pe", pe)  # 不参与梯度

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class AntTransformer(nn.Module):
    """金融序列回归, 使用首个时间位置聚合信息, 保留原版权重布局"""

    def __init__(
        self,
        input_dim: int,
        *,
        num_layers: int = 4,
        d_model: int = 256,
        num_heads: int = 8,
        cross_layer_heads: int = 4,
        d_ff: int = 1024,
        gate_hidden_dim: int = 64,
        dropout: float = 0.1,
        max_seq_len: int = 128,
        output_dim: int = 1,
        enable_layer_pruning: bool = True,
        use_cross_layer: bool = True,
        use_soft_gating: bool = True,
        use_grouped_freq_attention: bool = False,
        num_head_groups: int = 4,
        group_mix_coeff: float = 0.1,
    ):
        super().__init__()
        self.enable_layer_pruning = enable_layer_pruning
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        self.embed_norm = nn.LayerNorm(d_model)
        self.embed_drop = nn.Dropout(dropout)

        # ── 编码器 ──────────────────────────────────────────────
        self.encoder = AntEncoder(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            cross_layer_heads=cross_layer_heads,
            d_ff=d_ff,
            gate_hidden_dim=gate_hidden_dim,
            dropout=dropout,
            use_grouped_freq_attention=use_grouped_freq_attention,
            num_head_groups=num_head_groups,
            group_mix_coeff=group_mix_coeff,
            use_cross_layer=use_cross_layer,
            use_soft_gating=use_soft_gating,
        )

        # ── 回归头 ──────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_dim),
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier 初始化线性层, Embedding 正态初始化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        enable_pruning: bool | None = None,
    ) -> tuple[torch.Tensor, list, list]:
        """使用已知历史序列预测, 第一个位置必须有效

        Args:
            features: 有限特征张量 [批量, 时间, 特征], 长度不超过 max_seq_len
            attention_mask: 默认全有效, [批量, 时间] 中 0 表示填充
            enable_pruning: 默认沿用构造时的门控开关

        Returns:
            预测 [批量, output_dim], 逐层隐藏状态列表和门控列表, 不插补缺失值

        Raises:
            RuntimeError: 特征维数不匹配

        Example:
            >>> net = AntTransformer(3, num_layers=2)
            >>> net(torch.zeros(2, 5, 3))[0].shape
            torch.Size([2, 1])
        """
        key_padding_mask = None if attention_mask is None else attention_mask == 0
        x = self.input_proj(features)
        x = self.pos_encoding(x)
        x = self.embed_norm(x)
        x = self.embed_drop(x)

        # ② 编码
        h_final, all_hiddens, all_gates = self.encoder(
            x,
            key_padding_mask=key_padding_mask,
            enable_pruning=(
                self.enable_layer_pruning if enable_pruning is None else enable_pruning
            ),
        )

        # ③ 首位置池化(取第 0 个 token)
        cls_repr = h_final[:, 0, :]  # [B, D]

        # ④ 回归
        logits = self.classifier(cls_repr)  # [B, output_dim]

        return logits, all_hiddens, all_gates
