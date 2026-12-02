"""AllGather state exchange for equal, contiguous KDA sequence shards.

Ported from ``chenxi-torchturbo-kcp`` @ ``feat/ascendc-chunk-kda-cp``
(``_fla_npu_kda/cp.py``). Only reached when ``cp_context`` is passed to
:class:`~torchturbo.ops.providers.npu.kda.ChunkKDAFunction`; the single-rank
path keeps using the fused ``npu_chunk_kda_bwd`` entry and is unaffected.

The CP path deliberately uses the three-stage operators
(``chunk_kda_fwd_prepare`` / ``chunk_fwd_h`` / ``chunk_kda_fwd_finalize`` and
their backward counterparts) rather than the fused entry, because the fused
backward rejects ``dht``:

    npu_chunk_kda_bwd: initial_state and dht are not supported by the
    current fused backward.

All tensors here are head-major (``NTD`` for packed rank-3, ``BNSD`` for
rank-4), matching the kernel contract that saved token caches stay head-major.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class KDAContextParallel:
    """Local packed boundaries and ownership within an explicit CP group."""

    group: dist.ProcessGroup
    rank: int
    size: int
    cu_seqlens: tuple[int, ...]
    prefix: int
    suffix: int

    @classmethod
    def from_global_offsets(
        cls,
        offsets: list[int],
        local_tokens: int,
        group: dist.ProcessGroup,
    ) -> KDAContextParallel:
        """Intersect global packed sequences with this group's token shard."""
        if group is None:
            raise ValueError("KDA CP requires an explicit sequence-parallel group.")
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        if local_tokens <= 0 or offsets[0] != 0 or offsets[-1] != local_tokens * size:
            raise ValueError("KDA CP offsets must cover all equal, nonempty token shards.")
        if any(b < a for a, b in zip(offsets, offsets[1:])):
            raise ValueError("KDA CP offsets must be nondecreasing.")
        lo, hi = rank * local_tokens, (rank + 1) * local_tokens
        segments = [(a, b) for a, b in zip(offsets, offsets[1:])
                    if a < hi and b > lo and b > a]
        local_cu = (0, *(min(b, hi) - lo for _, b in segments))
        first_rank = segments[0][0] // local_tokens
        last_rank = (segments[-1][1] - 1) // local_tokens
        return cls(group, rank, size, local_cu, rank - first_rank, last_rank - rank)

    def exchange(self, summary: torch.Tensor, *, forward: bool, dtype: torch.dtype) -> torch.Tensor:
        """Merge only same-sequence predecessors or successors into a boundary."""
        from fla_npu.ops.ascendc import merge_fwd_bwd_kernel

        gathered = [torch.empty_like(summary) for _ in range(self.size)]
        dist.all_gather(gathered, summary.contiguous(), group=self.group)
        states = summary.new_zeros((len(self.cu_seqlens) - 1, summary.shape[0], 128, 128))
        count = self.prefix if forward else self.suffix
        if count:
            # The AscendC kernel demands rank-4 agHm [S, HV, 128, 256]; stack
            # gives [S, T, 128, 256]. See the shape contract note on summary
            # below: dim 1 must be HV, not the token count.
            merge_fwd_bwd_kernel(
                states[0 if forward else -1], torch.stack(gathered), count,
                self.rank, forward=forward, state_v_first=False,
            )
        return states.to(dtype=dtype)


class _CPAllGather(torch.autograd.Function):
    """AllGather for the convolution halo, with a cross-rank backward.

    ``dist.all_gather`` has no autograd binding when the outputs are a list, so
    the halo carries its own. Rank ``r`` consumes only rank ``r - 1``'s slice,
    so the backward is a one-step shift: every rank hands its own gradient to
    the predecessor that produced the slice. ``all_gather`` is used rather than
    ``reduce_scatter`` because the latter does not split per rank on HCCL, and
    the payload is only a few hundred elements.
    """

    @staticmethod
    def forward(
        ctx,
        tensor: torch.Tensor,
        group: dist.ProcessGroup,
        size: int,
        rank: int,
    ) -> tuple:
        ctx.group = group
        ctx.size = size
        ctx.rank = rank
        gathered = [torch.empty_like(tensor) for _ in range(size)]
        dist.all_gather(gathered, tensor.contiguous(), group=group)
        return tuple(gathered)

    @staticmethod
    def backward(ctx, *grads: torch.Tensor) -> tuple:
        # What this rank owes its predecessor: the gradient of the slice it
        # consumed, which belongs to rank - 1.
        send = grads[ctx.rank - 1] if ctx.rank > 0 else torch.zeros_like(grads[0])
        gathered = [torch.empty_like(send) for _ in range(ctx.size)]
        dist.all_gather(gathered, send.contiguous(), group=ctx.group)
        # What the successor owes this rank.
        if ctx.rank + 1 < ctx.size:
            return gathered[ctx.rank + 1], None, None, None
        return torch.zeros_like(send), None, None, None


def cp_conv_pad(
    x: torch.Tensor,
    weight: torch.Tensor,
    context: KDAContextParallel,
) -> tuple[torch.Tensor, list[int], int]:
    """Prepend the halo a shard inherits from its predecessor.

    ``causal_conv1d`` keeps the ``W - 1`` raw inputs preceding a sequence, so
    the history a shard needs is exactly the predecessor's last ``W - 1``
    tokens. It never depends on the predecessor's convolution output, so no
    operator call and no serial chain across ranks is needed: every rank slices
    its own tail and one small AllGather distributes them.

    The halo is prepended to the shard rather than passed as ``initial_state``
    because the operator mutates its state in place and therefore rejects a
    state that requires gradients. Prepending keeps the halo on the ordinary
    ``x`` path, where autograd routes its gradient back through ``torch.cat``
    into the predecessor's tokens for free.

    Returns the padded shard, the matching packed boundaries, and how many
    leading tokens the caller must drop from the output. ``context.prefix`` is
    zero when this shard starts on a real packed boundary, where the operator's
    implicit zero history is already correct; those ranks pad with zeros so
    every rank still joins the collective with the same shapes.
    """
    width = int(weight.shape[-1])
    halo = width - 1
    cu = list(context.cu_seqlens)
    if halo <= 0:
        return x, cu, 0
    if x.dim() != 3 or x.shape[0] != 1:
        raise ValueError(
            "KDA CP convolution expects a packed rank-3 shard with batch 1, "
            f"got shape={tuple(x.shape)}."
        )
    if x.shape[1] < halo:
        raise ValueError(
            "KDA CP shard is shorter than the convolution history: "
            f"{x.shape[1]} tokens for width {width}."
        )

    tail = x[:, -halo:, :].contiguous()
    gathered = _CPAllGather.apply(
        tail, context.group, context.size, context.rank,
    )
    if context.prefix > 0:
        head = gathered[context.rank - 1]
    else:
        # Numerically zero, but still attached so the graph stays symmetric.
        head = gathered[0] * 0.0

    padded = torch.cat([head, x], dim=1)
    # Only the first local segment continues a sequence that started on an
    # earlier rank, so only it grows; the rest keep their own boundaries.
    return padded, [0] + [c + halo for c in cu[1:]], halo


def cp_forward(
    context: KDAContextParallel,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    **gate_kwargs: Any,
) -> tuple:
    """Run fused Prepare, boundary exchange, FwdH and BSND Finalize.

    Inputs are packed head-major rank-3 tensors. Rank-4 views bridge the CP
    kernels; the caller reuses the single-rank adapter's saved-tensor handling.
    """
    from fla_npu.ops.ascendc import (
        chunk_fwd_h,
        chunk_kda_fwd_finalize,
        chunk_kda_fwd_prepare,
        pre_process_fwd_kernel_merged,
    )

    cu = list(context.cu_seqlens)
    q, k, v, g, beta = (t.unsqueeze(0) for t in (q, k, v, g, beta))
    saved = chunk_kda_fwd_prepare(
        q, k, v, g, beta, scale, layout="BNSD", cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        use_gate_in_kernel=True, epsilon=1e-6, use_exp2=True,
        backward_mode="save", **gate_kwargs,
    )
    gk, aqk, akk, w, u, qg, kg, qg_scaled, q_hat, k_hat, qr, kr, beta_eff = saved
    if context.suffix:
        summary = pre_process_fwd_kernel_merged(
            kg, w, u, gk=gk, cu_seqlens=cu[-2:], chunk_size=64,
        )[0]
        # hm is [Nseq, HV, K, V+K]; exactly one segment was requested, and the
        # merge kernel wants a per-head [HV, 128, 256] block.
        if summary.dim() == 4:
            summary = summary[0]
    else:
        summary = q.new_zeros((kg.shape[1], 128, 256), dtype=torch.float32)
    # FwdH selects its recurrent-state precision from initial_state.dtype.
    # Preserve FP32, matching the no-initial-state path, even for zero h0.
    h0 = context.exchange(summary, forward=True, dtype=torch.float32)
    h, v_new, _ = chunk_fwd_h(
        kg, w, u, gk=gk, initial_state=h0, cu_seqlens=cu,
        save_new_value=True, output_final_state=False, use_exp2=True,
    )
    o = chunk_kda_fwd_finalize(
        qg_scaled, aqk, v_new, h, cu_seqlens=cu, output_layout="BSND",
    )
    outputs = (o, None, gk, aqk, akk, w, u, qg, kg, v_new, h, h0)
    return outputs, q_hat, k_hat, qr, kr, beta_eff


def cp_backward_boundary(
    context: KDAContextParallel,
    qg: torch.Tensor,
    kg: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    gk: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Build the last local sequence's dht from same-sequence successors."""
    from fla_npu.ops.ascendc import pre_process_bwd_kernel_merged

    if context.prefix:
        # CP backward consumes unscaled qg and a low-precision gate prefix.
        # scale and chunk_size are keyword-only in the AscendC signature
        # (q, k, w, d_o, dv, g?, gk?, cu_seqlens?, scale=1.0, chunk_size=64).
        # Passing them positionally lands them in g/gk and silently drops the
        # scale, which corrupts dhm and every dht built from it.
        summary = pre_process_bwd_kernel_merged(
            qg, kg, w, do, dv,
            gk=gk.to(qg.dtype),
            # dhm describes the *first* local segment: dht_r sits right after
            # rank r's last segment, i.e. just before rank r+1's first one.
            cu_seqlens=list(context.cu_seqlens[:2]),
            scale=scale,
            chunk_size=64,
        )
        if summary.dim() == 4:
            summary = summary[0]
    else:
        summary = qg.new_zeros((kg.shape[1], 128, 256), dtype=torch.float32)
    # Unlike FwdH's state, the Dhu ABI requires dht to have q's low-precision dtype.
    return context.exchange(summary, forward=False, dtype=qg.dtype)