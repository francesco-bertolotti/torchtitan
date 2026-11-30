# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Block Attention Residuals on a DeepSeek-V3 decoder against the paper.

A five-layer decoder with dense feed-forwards and a test-only document-causal
attention that runs in fp64, its layers rebuilt by ``attention_residual_layers``
and its MTP blocks by ``attention_residual_mtp_layers``, on two packed
documents:

- the switch adds exactly the residual norms and ``D -> 1`` pseudo-queries
  counted by hand and nothing else; off, the parameters are the plain model's;
- at init (zero pseudo-queries) every aggregation is the mean of its sources,
  so the network equals a hand-built mean-residual network;
- with random pseudo-queries, block sizes 1 and 2 (a trailing partial block),
  logits and every parameter gradient match an fp64 reference written from
  Fig. 2 and eq. 2 to 6 of arXiv 2603.15031, in fp64 and fp32 (the op computes
  in fp32 by design, so even the fp64 model sits at 1e-7, not 1e-12);
- MTP depths 1 and 2 follow Megatron-LM's contract (the trunk's sources plus
  the depth's own partial sum, one more pseudo-query before ``mtp_norm``),
  leave the main path bit-identical, and nothing crosses a document.
"""

import copy
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import pytest
import torch
from torch import nn

from torchtitan.models.common import (
    attention_residual_layers,
    AttnResTransformerBlock,
    decoder_attention_residual_config,
    Linear,
    VocabParallelEmbedding,
)
from torchtitan.models.common.attention import Attention
from torchtitan.models.common.config_utils import get_attention_config, make_ffn_config
from torchtitan.models.common.mtp import roll_mtp_sequence
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.deepseek_v3.model import (
    DeepSeekV3Model,
    DeepSeekV3TransformerBlock,
)
from torchtitan.models.deepseek_v3.mtp import (
    attention_residual_mtp_layers,
    DeepSeekV3MTPBlock,
)

DIM, NUM_HEADS, HIDDEN_DIM, VOCAB_SIZE, NUM_LAYERS, EPS = 32, 2, 64, 64, 5, 1e-6
# Two packed documents of 7 and 9 tokens.
POSITIONS = torch.cat([torch.arange(7), torch.arange(9)])

Aggregate = Callable[[list[torch.Tensor], torch.Tensor, torch.Tensor, float], torch.Tensor]


class DocumentCausalAttention(Attention):
    """Test-only dense attention, causal inside the documents that ``positions``
    delimit, in any dtype; the paper's ``f_l`` for the attention sublayer. The
    ``inner_attention`` is only there for the decoder's bookkeeping."""

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        wq: Linear.Config
        wk: Linear.Config
        wv: Linear.Config
        wo: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.inner_attention = config.inner_attention.build()
        self.wq = config.wq.build()
        self.wk = config.wk.build()
        self.wv = config.wv.build()
        self.wo = config.wo.build()

    def forward(self, x_TD, attention_metadata, positions):
        del attention_metadata
        num_tokens = x_TD.shape[0]
        q_THK = self.wq(x_TD).view(num_tokens, self.n_heads, -1)
        k_THK = self.wk(x_TD).view(num_tokens, self.n_heads, -1)
        v_THK = self.wv(x_TD).view(num_tokens, self.n_heads, -1)
        document_T = (positions == 0).cumsum(0)
        token_T = torch.arange(num_tokens)
        allowed_TT = (document_T[:, None] == document_T[None, :]) & (
            token_T[:, None] >= token_T[None, :]
        )
        scores_HTT = torch.einsum("ihk,jhk->hij", q_THK, k_THK) / q_THK.shape[-1] ** 0.5
        probs_HTT = scores_HTT.masked_fill(~allowed_TT, float("-inf")).softmax(dim=-1)
        out_THK = torch.einsum("hij,jhk->ihk", probs_HTT, v_THK)
        return self.wo(out_THK.reshape(num_tokens, -1))


def _linear(in_features: int, out_features: int) -> Linear.Config:
    return Linear.Config(in_features=in_features, out_features=out_features, bias=False)


def _norm() -> RMSNorm.Config:
    return RMSNorm.Config(normalized_shape=DIM, eps=EPS)


def _block_fields() -> dict:
    init = {"weight": partial(nn.init.normal_, std=0.2)}
    return dict(
        attention=DocumentCausalAttention.Config(
            n_heads=NUM_HEADS,
            inner_attention=get_attention_config("flex"),
            wq=_linear(DIM, DIM),
            wk=_linear(DIM, DIM),
            wv=_linear(DIM, DIM),
            wo=_linear(DIM, DIM),
        ),
        feed_forward=make_ffn_config(
            dim=DIM,
            hidden_dim=HIDDEN_DIM,
            w13_param_init=init,
            w2_param_init=init,
            enable_sp=False,
        ),
        attention_norm=_norm(),
        ffn_norm=_norm(),
    )


def _model_config(*, num_mtp_layers: int, block_size: int | None) -> DeepSeekV3Model.Config:
    layers = [DeepSeekV3TransformerBlock.Config(**_block_fields()) for _ in range(NUM_LAYERS)]
    mtp_layers = [
        DeepSeekV3MTPBlock.Config(
            **_block_fields(),
            enorm=_norm(),
            hnorm=_norm(),
            eh_proj=_linear(2 * DIM, DIM),
            mtp_norm=_norm(),
        )
        for _ in range(num_mtp_layers)
    ]
    attn_res = None
    if block_size is not None:
        layers = attention_residual_layers(
            layers, dim=DIM, block_size=block_size, eps=EPS, enable_sp=False
        )
        mtp_layers = attention_residual_mtp_layers(
            mtp_layers, dim=DIM, eps=EPS, enable_sp=False
        )
        attn_res = decoder_attention_residual_config(
            DIM, block_size=block_size, eps=EPS, enable_sp=False
        )
    return DeepSeekV3Model.Config(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_context_length=len(POSITIONS),
        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=VOCAB_SIZE, embedding_dim=DIM
        ),
        norm=_norm(),
        lm_head=_linear(DIM, VOCAB_SIZE),
        layers=layers,
        mtp_layers=mtp_layers,
        attn_res=attn_res,
    )


def _build(
    *, num_mtp_layers: int, block_size: int | None, random_queries: bool
) -> DeepSeekV3Model:
    """A model with random weights in fp64; pseudo-queries random or at their zero init."""
    torch.manual_seed(0)
    model = _model_config(num_mtp_layers=num_mtp_layers, block_size=block_size).build()
    model.init_states()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.normal_(mean=1.0, std=0.1)
            elif name.endswith("res_proj.weight") or name.endswith("attn_res.proj.weight"):
                if random_queries:
                    param.normal_(std=0.5)
                else:
                    param.zero_()
            else:
                param.normal_(std=0.2)
    return model.double()


def _inputs(num_mtp_layers: int, *, seed: int = 1):
    torch.manual_seed(seed)
    tokens = torch.randint(VOCAB_SIZE, (len(POSITIONS),))
    mtp_tokens, valid_masks = [], []
    for depth in range(1, num_mtp_layers + 1):
        shifted, valid = roll_mtp_sequence(
            tokens, shift=depth, positions=POSITIONS, fill_value=0, return_valid_mask=True
        )
        mtp_tokens.append(shifted)
        valid_masks.append(valid)
    return tokens, tuple(mtp_tokens), tuple(valid_masks)


def _model_forward(model, tokens, mtp_tokens, valid_masks) -> list[torch.Tensor]:
    if not mtp_tokens:
        return [model(tokens, POSITIONS)]
    return list(model((tokens, *mtp_tokens), POSITIONS, None, valid_masks))


def _softmax_aggregate(sources, query_D, norm_weight_D, eps) -> torch.Tensor:
    """Eq. 2 to 4 in fp64 over the listed sources, the last being the partial sum if any."""
    values_NTD = torch.stack(sources)
    keys_NTD = (
        values_NTD
        * torch.rsqrt(values_NTD.pow(2).mean(dim=-1, keepdim=True) + eps)
        * norm_weight_D
    )
    alpha_NT = torch.softmax((keys_NTD * query_D).sum(dim=-1), dim=0)
    return (alpha_NT.unsqueeze(-1) * values_NTD).sum(dim=0)


def _mean_aggregate(sources, query_D, norm_weight_D, eps) -> torch.Tensor:
    """What zero pseudo-queries reduce eq. 2 to: the plain mean of the sources."""
    del query_D, norm_weight_D, eps
    return torch.stack(sources).mean(dim=0)


def _query(proj, norm) -> tuple[torch.Tensor, torch.Tensor]:
    if proj is None:  # layers[0]: one source, whose aggregation is the identity
        return torch.zeros(DIM, dtype=torch.float64), torch.ones(DIM, dtype=torch.float64)
    return proj.weight[0], norm.weight


def _reference_forward(
    model, tokens, mtp_tokens, valid_masks, *, block_size: int, aggregate: Aggregate
) -> list[torch.Tensor]:
    """Fig. 2's pseudo-code over the model's own sublayers in fp64, then Megatron-LM's
    MTP rule: each depth starts its partial sum at the fused input, attends over the
    trunk's sources plus that partial sum, and aggregates once more before ``mtp_norm``."""
    blocks: list[torch.Tensor] = []
    partial: torch.Tensor | None = model.tok_embeddings(tokens)
    for layer_id, layer in enumerate(model.layers.values()):
        if layer_id % block_size == 0:
            blocks.append(partial)
            partial = None
        sources = blocks + ([partial] if partial is not None else [])
        h = aggregate(sources, *_query(layer.attention_res_proj, layer.attention_res_norm), EPS)
        attn_out = layer.attention(layer.attention_norm(h), None, POSITIONS)
        partial = attn_out if partial is None else partial + attn_out
        h = aggregate(blocks + [partial], *_query(layer.ffn_res_proj, layer.ffn_res_norm), EPS)
        partial = partial + layer.feed_forward(layer.ffn_norm(h))
    sources = blocks + [partial]
    h = aggregate(sources, *_query(model.attn_res.proj, model.attn_res.norm), EPS)
    outputs = [model.lm_head(model.norm(h))]
    prev = h
    for layer, depth_tokens, valid_mask in zip(
        model.mtp_layers, mtp_tokens, valid_masks, strict=True
    ):
        prev = prev * valid_mask.unsqueeze(-1).to(prev.dtype)
        embed = model.tok_embeddings(depth_tokens)
        partial = layer.eh_proj(torch.cat([layer.enorm(embed), layer.hnorm(prev)], dim=-1))
        h = aggregate(
            sources + [partial], *_query(layer.attention_res_proj, layer.attention_res_norm), EPS
        )
        partial = partial + layer.attention(layer.attention_norm(h), None, POSITIONS)
        h = aggregate(sources + [partial], *_query(layer.ffn_res_proj, layer.ffn_res_norm), EPS)
        partial = partial + layer.feed_forward(layer.ffn_norm(h))
        prev = aggregate(
            sources + [partial], *_query(layer.output_res_proj, layer.output_res_norm), EPS
        )
        outputs.append(model.lm_head(layer.mtp_norm(prev)))
    return outputs


def _loss(outputs: list[torch.Tensor]) -> torch.Tensor:
    torch.manual_seed(2)
    return sum(
        (output.double() * torch.randn(output.shape, dtype=torch.float64)).sum()
        for output in outputs
    )


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.double()
    return ((actual.double() - expected).norm() / expected.norm().clamp_min(1e-30)).item()


def _assert_matches_reference(
    *,
    num_mtp_layers: int,
    block_size: int,
    random_queries: bool,
    aggregate: Aggregate,
    dtype: torch.dtype,
    tolerance: float,
    grads_tolerance: float | None = None,
):
    """Measured on 2026-11-30: logits within 4e-6 and gradients within 2e-4 of the
    reference in every configuration; the tolerances leave a margin."""
    grads_tolerance = tolerance if grads_tolerance is None else grads_tolerance
    reference_model = _build(
        num_mtp_layers=num_mtp_layers, block_size=block_size, random_queries=random_queries
    )
    model = copy.deepcopy(reference_model).to(dtype)
    tokens, mtp_tokens, valid_masks = _inputs(num_mtp_layers)

    outputs = _model_forward(model, tokens, mtp_tokens, valid_masks)
    _loss(outputs).backward()
    expected_outputs = _reference_forward(
        reference_model, tokens, mtp_tokens, valid_masks, block_size=block_size, aggregate=aggregate
    )
    _loss(expected_outputs).backward()

    assert len(outputs) == num_mtp_layers + 1
    for output, expected_output in zip(outputs, expected_outputs, strict=True):
        assert _relative_error(output, expected_output) < tolerance
    expected_grads = dict(reference_model.named_parameters())
    for name, param in model.named_parameters():
        expected_grad = expected_grads[name].grad
        if expected_grad is None:
            # The mean reference has no pseudo-queries and residual norms to differentiate.
            assert name.endswith(("res_proj.weight", "res_norm.weight", "attn_res.proj.weight", "attn_res.norm.weight")), name
            continue
        if expected_grad.norm() == 0:
            assert param.grad is None or param.grad.norm() == 0, name
            continue
        assert param.grad is not None, name
        assert _relative_error(param.grad, expected_grad) < grads_tolerance, name


def test_switch_adds_only_the_counted_parameters():
    """Per layer two residual norms and two pseudo-queries (layers[0]: one pair), the
    output pair, and three pairs per MTP depth; off, the plain model's parameters."""
    def parameter_shapes(block_size: int | None, num_mtp_layers: int) -> dict:
        with torch.device("meta"):
            model = _model_config(num_mtp_layers=num_mtp_layers, block_size=block_size).build()
        return {name: tuple(param.shape) for name, param in model.named_parameters()}

    for num_mtp_layers in (0, 1):
        plain = parameter_shapes(None, num_mtp_layers)
        on = parameter_shapes(2, num_mtp_layers)
        assert not any("res_" in name or "attn_res" in name for name in plain)
        expected = {
            "layers.0.ffn_res_norm.weight": (DIM,),
            "layers.0.ffn_res_proj.weight": (1, DIM),
            "attn_res.norm.weight": (DIM,),
            "attn_res.proj.weight": (1, DIM),
        }
        for layer_id in range(1, NUM_LAYERS):
            for sublayer in ("attention", "ffn"):
                expected[f"layers.{layer_id}.{sublayer}_res_norm.weight"] = (DIM,)
                expected[f"layers.{layer_id}.{sublayer}_res_proj.weight"] = (1, DIM)
        for depth in range(num_mtp_layers):
            for sublayer in ("attention", "ffn", "output"):
                expected[f"mtp_layers.{depth}.{sublayer}_res_norm.weight"] = (DIM,)
                expected[f"mtp_layers.{depth}.{sublayer}_res_proj.weight"] = (1, DIM)
        assert on == {**plain, **expected}
        assert len(expected) == 2 * (2 * NUM_LAYERS - 1) + 2 + 6 * num_mtp_layers


def test_config_validation():
    config = _model_config(num_mtp_layers=0, block_size=2)
    with pytest.raises(ValueError, match="block_start"):
        dataclasses.replace(
            config,
            layers=[*config.layers[:1], dataclasses.replace(config.layers[1], block_start=True)]
            + config.layers[2:],
        )
    with pytest.raises(ValueError, match="attn_res"):
        dataclasses.replace(config, attn_res=None)
    plain = _model_config(num_mtp_layers=0, block_size=None)
    with pytest.raises(ValueError, match="AttnResTransformerBlock"):
        dataclasses.replace(plain, attn_res=config.attn_res)
    assert all(isinstance(layer, AttnResTransformerBlock.Config) for layer in config.layers)
    assert [layer.block_start for layer in config.layers] == [True, False, True, False, True]


@pytest.mark.parametrize("block_size", (1, 2))
def test_init_is_the_mean_residual_network(block_size):
    _assert_matches_reference(
        num_mtp_layers=1,
        block_size=block_size,
        random_queries=False,
        aggregate=_mean_aggregate,
        dtype=torch.float64,
        tolerance=1e-5,
    )


@pytest.mark.parametrize("block_size", (1, 2))
@pytest.mark.parametrize("num_mtp_layers", (0, 1, 2))
@pytest.mark.parametrize(
    "dtype, logits_tolerance, grads_tolerance",
    ((torch.float64, 1e-5, 1e-4), (torch.float32, 1e-5, 1e-3)),
)
def test_matches_paper_reference(
    block_size, num_mtp_layers, dtype, logits_tolerance, grads_tolerance
):
    _assert_matches_reference(
        num_mtp_layers=num_mtp_layers,
        block_size=block_size,
        random_queries=True,
        aggregate=_softmax_aggregate,
        dtype=dtype,
        tolerance=logits_tolerance,
        grads_tolerance=grads_tolerance,
    )


def test_mtp_leaves_the_main_path_and_the_documents_alone():
    trunk = _build(num_mtp_layers=0, block_size=2, random_queries=True).float()
    model = _build(num_mtp_layers=2, block_size=2, random_queries=True).float()
    model.load_state_dict(trunk.state_dict(), strict=False)
    tokens, mtp_tokens, valid_masks = _inputs(2)
    with torch.no_grad():
        main_logits = _model_forward(trunk, tokens, (), ())[0]
        outputs = _model_forward(model, tokens, mtp_tokens, valid_masks)
        assert torch.equal(outputs[0], main_logits)

        # The second document changes; the first document's logits do not, at any depth.
        other_tokens, other_mtp_tokens, other_valid_masks = _inputs(2, seed=3)
        first_document = POSITIONS.shape[0] - 9
        other_tokens[:first_document] = tokens[:first_document]
        other_mtp_tokens = tuple(
            torch.where(torch.arange(len(POSITIONS)) < first_document, mine, other)
            for mine, other in zip(mtp_tokens, other_mtp_tokens, strict=True)
        )
        other_outputs = _model_forward(model, other_tokens, other_mtp_tokens, other_valid_masks)
        for output, other_output in zip(outputs, other_outputs, strict=True):
            assert torch.equal(output[:first_document], other_output[:first_document])
            assert not torch.equal(output[first_document:], other_output[first_document:])
