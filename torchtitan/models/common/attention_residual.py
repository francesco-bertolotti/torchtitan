# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Block Attention Residuals (AttnRes, arXiv 2603.15031) for pre-norm decoders.

Every sublayer (attention, feed-forward, the final norm) reads its residual
input from a softmax attention over depth instead of the plain sum: the sources
are the token embedding, the summed sublayer outputs of each completed block of
``block_size`` layers and, inside a block, the running partial sum (paper
eq. 2 to 6). Keys are the RMSNorm'd sources, the pseudo-query is a
zero-initialized ``D -> 1`` projection, so every source has the same weight at
init (paper Section 5), and the softmax runs in fp32.

``AttentionResidual`` is the aggregation, ``DecoderAttentionResidual`` the
decoder's output head and block schedule; ``AttnResTransformerBlock`` and
``attention_residual_layers`` in ``decoder.py`` are the block and the way a
model switches its layers on. The paper's block size S counts sublayers:
S = 2 * ``block_size``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from torchtitan.config.function import Function
from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder_sharding import (
    tp_unsharded_weight_sharding_config,
)
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm

# Shape suffixes:
# T = packed tokens, D = model dimension, N = attention-residual entries.


class AttentionResidual(Function[torch.Tensor]):
    """Configurable callable for the block-level attention residual aggregation."""

    @dataclass(kw_only=True, slots=True)
    class Config(Function.Config):
        pass

    def __init__(self, config: Config) -> None:
        pass

    # N grows across attention-residual blocks, so keep one shape-polymorphic graph.
    @local_compile("attention_residual", batch_invariant=True, dynamic=True)
    def __call__(
        self,
        partial_block_TD: torch.Tensor | None,
        block_residual_TND: torch.Tensor,
        projection: Linear,
        norm: RMSNorm,
    ) -> torch.Tensor:
        """Apply Kimi's block-level attention residual in FP32."""
        assert norm.eps is not None

        values_TND = (
            block_residual_TND
            if partial_block_TD is None
            else torch.cat((block_residual_TND, partial_block_TD.unsqueeze(1)), dim=1)
        )
        values_float = values_TND.float()
        variance = values_float.pow(2).mean(dim=-1, keepdim=True)
        keys_TND = values_float * torch.rsqrt(variance + norm.eps)
        score_weight_D = norm.weight.float() * projection.weight.squeeze(0).float()
        scores_TN = (keys_TND * score_weight_D).sum(dim=-1)
        probs_TN1 = torch.softmax(scores_TN, dim=-1).unsqueeze(-1)
        output_TD = (probs_TN1 * values_float).sum(dim=1)
        return output_TD.to(values_TND.dtype)


def residual_norm_config(dim: int, *, eps: float, enable_sp: bool) -> RMSNorm.Config:
    """RMSNorm of one aggregation's keys; the weight stays TP-unsharded, as in Kimi K3."""
    return RMSNorm.Config(
        normalized_shape=dim,
        eps=eps,
        param_init={"weight": nn.init.ones_},
        sharding_config=tp_unsharded_weight_sharding_config(token_sharded=enable_sp),
    )


def residual_proj_config(dim: int, *, enable_sp: bool) -> Linear.Config:
    """One aggregation's ``D -> 1`` pseudo-query, zero-initialized (paper Section 5)."""
    return Linear.Config(
        in_features=dim,
        out_features=1,
        bias=False,
        param_init={"weight": nn.init.zeros_},
        sharding_config=tp_unsharded_weight_sharding_config(token_sharded=enable_sp),
    )


class DecoderAttentionResidual(Module):
    """A decoder's output aggregation before its final norm, and its block schedule."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        block_size: int
        """Transformer layers per depth block. The paper's block size S counts
        sublayers, S = 2 * block_size. Layers past the last multiple of
        ``block_size`` form a trailing partial block whose running sum is the
        last source of the output aggregation (paper eq. 6)."""
        norm: RMSNorm.Config
        proj: Linear.Config
        attention_residual: AttentionResidual.Config = field(
            default_factory=AttentionResidual.Config
        )

        def __post_init__(self) -> None:
            if self.block_size < 1:
                raise ValueError(f"block_size must be positive, got {self.block_size}.")

    def __init__(self, config: Config):
        super().__init__()
        self.norm = config.norm.build()
        self.proj = config.proj.build()
        self.attention_residual = config.attention_residual.build()

    def forward(
        self,
        partial_block_TD: torch.Tensor | None,
        block_residual_TND: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate the bank of completed block sums and the trailing partial sum."""
        return self.attention_residual(
            partial_block_TD, block_residual_TND, self.proj, self.norm
        )


def decoder_attention_residual_config(
    dim: int, *, block_size: int, eps: float, enable_sp: bool
) -> DecoderAttentionResidual.Config:
    """The output head of a decoder whose layers come from ``attention_residual_layers``."""
    return DecoderAttentionResidual.Config(
        block_size=block_size,
        norm=residual_norm_config(dim, eps=eps, enable_sp=enable_sp),
        proj=residual_proj_config(dim, enable_sp=enable_sp),
    )
