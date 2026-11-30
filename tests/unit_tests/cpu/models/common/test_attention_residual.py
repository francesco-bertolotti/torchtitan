# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The attention residual aggregation against two independent references.

``AttentionResidual`` computes eq. 2 to 4 of arXiv 2603.15031, a softmax over
depth sources with RMSNorm'd keys and a learned pseudo-query. The forward and
every gradient are checked for 1 to 6 sources, with and without a partial sum,
in fp32 and bf16, against (a) the equations written out in fp64 and (b) the
eager forward math of Megatron-LM's implementation, ported verbatim. The Kimi
K3 GPU test compares the compiled op with a copy of its own math; this one
catches a change to the math or its precision.
"""

import itertools

import pytest
import torch

from torchtitan.models.common import AttentionResidual, Linear
from torchtitan.models.common.nn_modules import RMSNorm


def _paper_reference(
    values_NTD: torch.Tensor, query_D: torch.Tensor, norm_weight_D: torch.Tensor, eps: float
) -> torch.Tensor:
    """Eq. 2 to 4 in fp64: alpha_i = softmax_i(q . RMSNorm(k_i)), output = sum_i alpha_i v_i."""
    values_NTD = values_NTD.double()
    keys_NTD = (
        values_NTD
        * torch.rsqrt(values_NTD.pow(2).mean(dim=-1, keepdim=True) + eps)
        * norm_weight_D.double()
    )
    scores_NT = (keys_NTD * query_D.double()).sum(dim=-1)
    alpha_NT = torch.softmax(scores_NT, dim=0)
    return (alpha_NT.unsqueeze(-1) * values_NTD).sum(dim=0)


def _megatron_forward_math(
    pseudo_query: torch.Tensor,
    key_norm_weight: torch.Tensor,
    eps: float,
    values: list[torch.Tensor],
) -> torch.Tensor:
    """``_attn_res_fwd_math`` of Megatron-LM dev's ``attention_residual.py``, verbatim but
    for the saved statistics it also returns."""
    q = (pseudo_query * key_norm_weight).float()  # [h]

    dots = []
    rstds = []
    for value in values:
        v32 = value.float()
        mean_sq = v32.pow(2).mean(dim=-1)  # [...]
        rstds.append(torch.rsqrt(mean_sq + eps))
        dots.append(torch.matmul(v32, q))
    dots = torch.stack(dots)  # [n, ...]
    rstds = torch.stack(rstds)  # [n, ...]
    alpha = torch.softmax(dots * rstds, dim=0)  # [n, ...] fp32

    out32 = None
    for j, value in enumerate(values):
        term = alpha[j].unsqueeze(-1) * value.float()
        out32 = term if out32 is None else out32 + term
    return out32.to(values[0].dtype)


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.double()
    return ((actual.double() - expected).norm() / expected.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize(
    "num_sources, has_partial, dtype",
    list(
        itertools.product(
            range(1, 7), (False, True), (torch.float32, torch.bfloat16)
        )
    ),
)
def test_matches_paper_and_megatron(num_sources, has_partial, dtype):
    torch.manual_seed(0)
    num_tokens, dim = 16, 32
    tolerance = 1e-5 if dtype == torch.float32 else 1e-2
    projection = Linear.Config(in_features=dim, out_features=1, bias=False).build()
    norm = RMSNorm.Config(normalized_shape=dim, eps=1e-5).build()
    with torch.no_grad():
        projection.weight.normal_(std=0.5)
        norm.weight.normal_(mean=1.0, std=0.1)
    # Sources of very different magnitude: the RMSNorm of the keys must level them.
    scale_N11 = (2.0 ** torch.arange(num_sources)).view(-1, 1, 1)
    block_residual_TND = (
        (torch.randn(num_sources, num_tokens, dim) * scale_N11).transpose(0, 1).to(dtype)
    )
    partial_block_TD = torch.randn(num_tokens, dim).to(dtype) if has_partial else None
    grad_output_TD = torch.randn(num_tokens, dim)

    def run(fn):
        """The forward and the gradients w.r.t. the bank, the two weights and the partial."""
        bank_TND = block_residual_TND.clone().requires_grad_()
        partial_TD = (
            partial_block_TD.clone().requires_grad_() if partial_block_TD is not None else None
        )
        output_TD = fn(bank_TND, partial_TD)
        inputs = [bank_TND, projection.weight, norm.weight]
        if partial_TD is not None:
            inputs.append(partial_TD)
        grads = torch.autograd.grad(output_TD, inputs, grad_output_TD.to(output_TD.dtype))
        return output_TD, grads

    def op(bank_TND, partial_TD):
        return AttentionResidual.Config().build()(partial_TD, bank_TND, projection, norm)

    def paper(bank_TND, partial_TD):
        values_NTD = bank_TND.transpose(0, 1)
        if partial_TD is not None:
            values_NTD = torch.cat((values_NTD, partial_TD.unsqueeze(0)))
        return _paper_reference(values_NTD, projection.weight[0], norm.weight, norm.eps)

    def megatron(bank_TND, partial_TD):
        values = list(bank_TND.unbind(dim=1))
        if partial_TD is not None:
            values.append(partial_TD)
        return _megatron_forward_math(projection.weight[0], norm.weight, norm.eps, values)

    results = {
        name: run(fn) for name, fn in (("op", op), ("paper", paper), ("megatron", megatron))
    }
    for reference in ("paper", "megatron"):
        output_TD, grads = results["op"]
        expected_output_TD, expected_grads = results[reference]
        assert _relative_error(output_TD, expected_output_TD) < tolerance, reference
        for grad, expected_grad in zip(grads, expected_grads, strict=True):
            if expected_grad.norm() == 0:  # one source: the softmax is constant
                assert grad.norm() == 0, reference
            else:
                assert _relative_error(grad, expected_grad) < tolerance, reference
