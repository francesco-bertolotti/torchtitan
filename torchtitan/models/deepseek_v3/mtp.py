# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, fields

import spmd_types as spmd
import torch
import torch_remat as remat

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_dense_sp_enabled, spmd_mesh_group
from torchtitan.models.common.attention import (
    FlexAttentionMetadata,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.attention_residual import (
    residual_norm_config,
    residual_proj_config,
)
from torchtitan.models.common.decoder import AttnResTransformerBlock, TransformerBlock
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.nn_modules import RMSNorm


def _maybe_shard_mtp_valid_mask_across_tp(
    mtp_input_valid_mask_T: torch.Tensor,
) -> torch.Tensor:
    """Shard the validity mask to match sequence-parallel MTP activations."""
    if not spmd_dense_sp_enabled():
        return mtp_input_valid_mask_T
    tp_group = spmd_mesh_group(MeshAxisName.TP)
    if tp_group is None:
        return mtp_input_valid_mask_T
    return spmd.redistribute(
        mtp_input_valid_mask_T,
        tp_group,
        src=spmd.R,
        dst=spmd.S(0),
        backward_options={"op_dtype": mtp_input_valid_mask_T.dtype},
    )


def _fuse_mtp_input(
    block: "DeepSeekV3MTPBlock | AttnResDeepSeekV3MTPBlock",
    mtp_input_embed: torch.Tensor,
    prev_embed: torch.Tensor,
    mtp_input_valid_mask: torch.Tensor,
    padding_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``eh_proj(cat(enorm(embedding), hnorm(hidden)))`` and this depth's padding mask."""
    mtp_padding_mask_T = ~mtp_input_valid_mask
    if padding_mask is not None:
        mtp_padding_mask_T = mtp_padding_mask_T | padding_mask
    # Under SP, prev_embed already arrives Shard(0) from the preceding
    # decoder or MTP block, while the validity mask arrives replicated.
    # The old module boundary implicitly sharded only this mask; do that
    # explicitly here. The MoE owns padding-mask sharding for its branch.
    local_mtp_input_valid_mask_T = _maybe_shard_mtp_valid_mask_across_tp(
        mtp_input_valid_mask
    )
    prev_embed = prev_embed * local_mtp_input_valid_mask_T.unsqueeze(-1).to(
        dtype=prev_embed.dtype
    )
    h = block.eh_proj(
        torch.cat([block.enorm(mtp_input_embed), block.hnorm(prev_embed)], dim=-1)
    )
    # attention_norm and the residual add read the eh_proj output with bare ops.
    remat.recompute_needs_tensor(h)
    return h, mtp_padding_mask_T


class DeepSeekV3MTPBlock(TransformerBlock):
    """DeepSeek-V3 MTP block.

    The block implements the DeepSeek-V3 fusion:

    ``eh_proj(cat(enorm(shifted_embedding), hnorm(previous_hidden)))``

    followed by one regular transformer block. ``forward`` returns the
    pre-norm hidden state for the next MTP depth and the ``mtp_norm`` output
    for the LM head.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        enorm: RMSNorm.Config
        hnorm: RMSNorm.Config
        eh_proj: Linear.Config
        mtp_norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.enorm = config.enorm.build()
        self.hnorm = config.hnorm.build()
        self.eh_proj = config.eh_proj.build()
        self.mtp_norm = config.mtp_norm.build()

        self.feed_forward = config.feed_forward.build()

    def forward(
        self,
        mtp_input_embed: torch.Tensor,
        prev_embed: torch.Tensor,
        mtp_input_valid_mask: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, mtp_padding_mask_T = _fuse_mtp_input(
            self, mtp_input_embed, prev_embed, mtp_input_valid_mask, padding_mask
        )
        attn_out = self.attention(self.attention_norm(h), attention_metadata, positions)
        # The residual add reads the attention output with a bare op.
        remat.recompute_needs_tensor(attn_out)
        h = h + attn_out
        if isinstance(self.feed_forward, MoE):
            ffn_out = self.feed_forward(
                self.ffn_norm(h),
                padding_mask_T=mtp_padding_mask_T,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            ffn_out = self.feed_forward(self.ffn_norm(h))
        # The residual add reads the feed-forward output with a bare op.
        remat.recompute_needs_tensor(ffn_out)
        h = h + ffn_out
        return h, maybe_gather_tp_input(self.mtp_norm, self.mtp_norm(h))


class AttnResDeepSeekV3MTPBlock(AttnResTransformerBlock):
    """DeepSeek-V3 MTP block with Block Attention Residuals.

    The paper (arXiv 2603.15031) has no MTP; this is Megatron-LM's contract:
    the fused input ``eh_proj(cat(enorm(embedding), hnorm(hidden)))`` is this
    depth's fresh partial sum (``block_start=False``, never a new block), both
    sublayers attend over the trunk's bank, which includes the trunk's trailing
    partial block, and the depth ends with its own output aggregation over the
    bank and its partial sum before ``mtp_norm``. ``forward`` returns that
    aggregated state for the next depth and the ``mtp_norm`` output for the
    LM head.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AttnResTransformerBlock.Config):
        enorm: RMSNorm.Config
        hnorm: RMSNorm.Config
        eh_proj: Linear.Config
        mtp_norm: RMSNorm.Config
        output_res_norm: RMSNorm.Config
        output_res_proj: Linear.Config

        def __post_init__(self) -> None:
            AttnResTransformerBlock.Config.__post_init__(self)
            if self.block_start or self.attention_res_proj is None:
                raise ValueError(
                    "An MTP block never opens a depth block and aggregates before "
                    "its attention: block_start=False and the attention residual "
                    "norm and projection are required."
                )

    def __init__(self, config: Config):
        super().__init__(config)
        self.enorm = config.enorm.build()
        self.hnorm = config.hnorm.build()
        self.eh_proj = config.eh_proj.build()
        self.mtp_norm = config.mtp_norm.build()
        self.output_res_norm = config.output_res_norm.build()
        self.output_res_proj = config.output_res_proj.build()

    def forward(  # pyrefly: ignore[bad-override]
        self,
        mtp_input_embed: torch.Tensor,
        prev_embed: torch.Tensor,
        block_residual_TND: torch.Tensor,
        mtp_input_valid_mask: torch.Tensor,
        attention_metadata: FlexAttentionMetadata | VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_TD, mtp_padding_mask_T = _fuse_mtp_input(
            self, mtp_input_embed, prev_embed, mtp_input_valid_mask, padding_mask
        )
        prefix_sum_TD, ffn_out_TD, _ = self._sublayers(
            h_TD,
            block_residual_TND,
            attention_metadata,
            positions,
            padding_mask=mtp_padding_mask_T,
            aux_loss_denominator=aux_loss_denominator,
        )
        # The output aggregation reads the sum with bare ops: a saved trailing-add
        # region (the main layers' pattern) would be a placeholder during recompute.
        remat.recompute_needs_tensor(ffn_out_TD)
        h_TD = prefix_sum_TD + ffn_out_TD
        h_TD = self.attention_residual(
            h_TD, block_residual_TND, self.output_res_proj, self.output_res_norm
        )
        return h_TD, maybe_gather_tp_input(self.mtp_norm, self.mtp_norm(h_TD))


def attention_residual_mtp_layers(
    mtp_layers: list[DeepSeekV3MTPBlock.Config],
    *,
    dim: int,
    eps: float,
    enable_sp: bool,
) -> list[AttnResDeepSeekV3MTPBlock.Config]:
    """Rebuild MTP block configs as ``AttnResDeepSeekV3MTPBlock`` configs.

    The counterpart of ``attention_residual_layers`` for the MTP depths: each
    block keeps its fields and gains three aggregations (attention,
    feed-forward, output), each a residual norm and a zero-initialized
    ``D -> 1`` pseudo-query.
    """
    return [
        AttnResDeepSeekV3MTPBlock.Config(
            **{
                f.name: getattr(layer, f.name)
                for f in fields(DeepSeekV3MTPBlock.Config)
            },
            block_start=False,
            attention_res_norm=residual_norm_config(dim, eps=eps, enable_sp=enable_sp),
            attention_res_proj=residual_proj_config(dim, enable_sp=enable_sp),
            ffn_res_norm=residual_norm_config(dim, eps=eps, enable_sp=enable_sp),
            ffn_res_proj=residual_proj_config(dim, enable_sp=enable_sp),
            output_res_norm=residual_norm_config(dim, eps=eps, enable_sp=enable_sp),
            output_res_proj=residual_proj_config(dim, enable_sp=enable_sp),
        )
        for layer in mtp_layers
    ]
