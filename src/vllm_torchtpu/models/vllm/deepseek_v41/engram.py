# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TPU Engram n-gram hashing, POSIX shared-memory storage, and 1-D int32 staging."""

from __future__ import annotations

import tempfile
from contextlib import ExitStack
from typing import cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch._dynamo import mark_dynamic
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_engram_dp_group,
    get_engram_dp_size,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.models.deepseek_v41.common import engram as upstream
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache

from .cache import DsV41CacheMixin, write_cache

_INVALID_SCALE: int = 255
_FP32_MANTISSA_BITS: int = 23
_TPU_LANE_ALIGNMENT: int = 128
_WORD_BYTES: int = 4
_DEFAULT_ENGRAM_BLOCK_SIZE: int = 32
_DUMMY_SCALE_INV: int = 127


def dequant_fp8_rows(
    raw: Tensor,
    scale: Tensor,
    block_size: int,
) -> Tensor:
    """Dequantize ``uint8[..., dim]`` FP8 E4M3FN rows with E8M0 ``scale`` to BF16.

    Shapes: raw=(..., dim), scale=(..., dim // block_size) -> bfloat16(..., dim).
    Blocks with ``scale == 255`` map deterministically to ``0.0``.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if raw.ndim < 1 or raw.shape[-1] % block_size != 0:
        raise ValueError(
            f"raw trailing dim must be divisible by block_size={block_size}, "
            f"got {tuple(raw.shape)}"
        )
    expected_scale_shape = (*raw.shape[:-1], raw.shape[-1] // block_size)
    if tuple(scale.shape) != expected_scale_shape:
        raise ValueError(
            f"Expected scale shape {expected_scale_shape}, got {tuple(scale.shape)}"
        )
    fp8_blocks = raw.view(torch.float8_e4m3fn).unflatten(-1, (-1, block_size)).float()
    scale_i32 = scale.to(torch.int32)
    invalid = (scale_i32 == _INVALID_SCALE).unsqueeze(-1)
    # Avoid shifting exponent 255 before float32 bitcast: 255<<23 is IEEE NaN/Inf.
    safe_scale = torch.where(scale_i32 == _INVALID_SCALE, 0, scale_i32)
    power = (safe_scale << _FP32_MANTISSA_BITS).view(torch.float32).unsqueeze(-1)
    zero = torch.zeros((), dtype=torch.bfloat16, device=raw.device)
    dequantized = (fp8_blocks * power).to(torch.bfloat16)
    return torch.where(invalid, zero, dequantized).flatten(-2)


def _unpack_bytes(words: Tensor, num_bytes: int) -> Tensor:
    return words.contiguous().view(torch.uint8).reshape(-1)[:num_bytes]


def _gather_engram_rows(rows: Tensor, dim: int) -> Tensor:
    width = rows.shape[-1]
    # Avoid unaligned BF16 collectives on TPU: pad last dim to 128 lanes before gather.
    pad = (-width) % _TPU_LANE_ALIGNMENT
    padded = F.pad(rows, (0, pad)) if pad else rows
    gathered = tensor_model_parallel_all_gather(padded, dim=dim)
    if pad:
        return gathered[..., :width].contiguous()
    return gathered


def _dp_gather_engram_rows(staged: Tensor, num_tokens: int) -> Tensor:
    dp_group = get_engram_dp_group()
    if dp_group is None or dp_group.world_size <= 1:
        return staged[:num_tokens]
    dp_size = dp_group.world_size
    tokens_per_rank = staged.shape[0] // dp_size
    num_heads = staged.shape[1]
    width = staged.shape[2]
    pad = (-width) % _TPU_LANE_ALIGNMENT
    padded = F.pad(staged, (0, pad)) if pad else staged
    gathered = dp_group.all_gather(padded, dim=0)
    if pad:
        gathered = gathered[..., :width]
    start = dp_group.rank_in_group * tokens_per_rank
    selected = gathered.view(dp_size, dp_size * tokens_per_rank, num_heads, width)[
        :, start : start + num_tokens
    ]
    return (
        selected.transpose(0, 1)
        .reshape(num_tokens, dp_size * num_heads, width)
        .contiguous()
    )


class TpuDPSharedEngramStorage(upstream.DPSharedEngramStorage):
    """POSIX ``/dev/shm`` host weights shared across a node-local Engram DP group."""

    def _allocate(self, num_bytes: int) -> Tensor:
        if num_bytes <= 0:
            raise ValueError(
                f"Shared Engram allocation must be positive, got {num_bytes}"
            )
        group = self.group
        with ExitStack() as stack:
            path: str | None = None
            error: str | None = None
            if group.rank_in_group == 0:
                try:
                    upstream.check_shm_free_space(num_bytes)
                    shm_file = stack.enter_context(
                        tempfile.NamedTemporaryFile(
                            prefix="vllm_tpu_engram_", dir=upstream.SHM_PATH
                        )
                    )
                    shm_file.truncate(num_bytes)
                    path = shm_file.name
                except (OSError, RuntimeError, ValueError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
            path, error = cast(
                tuple[str | None, str | None],
                group.broadcast_object((path, error)),
            )
            if error is not None:
                raise RuntimeError(
                    "Engram shared-memory creation failed on EDP rank 0: " + error
                )

            tensor: Tensor | None = None
            try:
                assert path is not None
                untyped = torch.UntypedStorage.from_file(
                    path, shared=True, nbytes=num_bytes
                )
                # pyrefly: ignore[bad-argument-type] -- UntypedStorage backs set_
                tensor = torch.empty(0, dtype=torch.uint8, device="cpu").set_(untyped)
            except (OSError, RuntimeError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"

            # Avoid unlinking /dev/shm path before peer ranks map it: gather as a fence.
            errors: list[str | None] = [None] * group.world_size
            dist.all_gather_object(errors, error, group=group.cpu_group)
            failures = "; ".join(
                f"EDP rank {rank}: {rank_error}"
                for rank, rank_error in enumerate(errors)
                if rank_error is not None
            )
            if failures:
                raise RuntimeError(
                    "Engram shared-memory initialization failed: " + failures
                )
            assert tensor is not None
            return tensor

    def get_views(self, weight: Tensor, scales: Tensor) -> tuple[Tensor, Tensor]:
        """Verify parameter storage pointers match ``/dev/shm`` and return views."""
        if (weight.data_ptr(), scales.data_ptr()) != (
            self.weight.data_ptr(),
            self.weight_scale_inv.data_ptr(),
        ):
            raise RuntimeError("Shared Engram parameter storage must not be replaced")
        return self.weight, self.weight_scale_inv


class NgramHashState(upstream.NgramHashState):
    """TPU n-gram hash state with 4-D SWA block sizing and ``null_block=0`` guard."""

    def ensure_cache(self) -> bool:
        """Synchronize ``block_size`` from ``swa_cache_module`` and size slot cache."""
        swa = cast(DeepseekV4SWACache, self.swa_cache_module)
        kv_cache = cast(Tensor | None, swa.kv_cache)
        # Avoid mutating module state during torch.compile: Dynamo exports SymInts.
        if torch.compiler.is_compiling():
            if self.use_slot_cache:
                return self._cache is not None
            return kv_cache is not None and kv_cache.numel() > 0

        if kv_cache is not None and kv_cache.numel() > 0:
            if kv_cache.ndim < 2:
                raise ValueError(
                    f"Expected >=2D kv_cache tensor, got {tuple(kv_cache.shape)}"
                )
            resolved_block_size: int | None = int(
                kv_cache.shape[2] if kv_cache.ndim == 4 else kv_cache.shape[1]
            )
        else:
            resolved_block_size = cast(int | None, swa.block_size)
        if resolved_block_size is not None and resolved_block_size <= 0:
            raise ValueError(
                f"swa_cache_module block_size must be positive, "
                f"got {resolved_block_size}"
            )
        if (
            self.use_slot_cache
            and resolved_block_size is not None
            and self.block_size != resolved_block_size
        ):
            self.block_size = int(resolved_block_size)
            self._kv_cache_ref = None
        if kv_cache is None:
            self._cache = None
            self._kv_cache_ref = None
            return False
        return super().ensure_cache()

    def _lookup_slot_cache(
        self,
        past: Tensor,
        reqs: Tensor,
        block_table: Tensor | None,
        min_block: int,
    ) -> Tensor:
        if self._cache is None or block_table is None:
            raise RuntimeError(
                "NgramHashState requires initialized slot cache and block_table"
            )
        block_size = self.block_size
        num_cols = block_table.shape[1]
        logical_pos = past.int().clamp(0, num_cols * block_size - 1)
        block_reqs = reqs.int().clamp(max=block_table.shape[0] - 1)
        table_idx = (block_reqs * num_cols + logical_pos // block_size).reshape(-1)
        blocks = (
            block_table.int()
            .reshape(-1)
            .index_select(0, table_idx)
            .view_as(logical_pos)
        )
        cache_slots = (blocks * block_size + logical_pos % block_size).clamp(
            0, self._cache.numel() - 1
        )
        gathered = self._cache.index_select(0, cache_slots.reshape(-1)).view_as(
            cache_slots
        )
        # Avoid reading block 0 when null_block=True: evicted slots map to DEAD_ID.
        return gathered.masked_fill(blocks < min_block, upstream.DEAD_ID)

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        query_start_loc: Tensor,
        dead_mask: Tensor,
        lookback_token_ids: Tensor,
        lookback_dead_mask: Tensor,
        slot_mapping: Tensor | None,
        block_table: Tensor | None,
    ) -> Tensor:
        """Update slot cache outside ``null_block=0`` and compute n-gram hashes."""
        token_count = input_ids.numel()
        num_layers, ngram_size = self.multipliers.shape
        if token_count == 0:
            num_cols = (ngram_size - 1) * self.primes.shape[-1]
            return input_ids.new_empty((0, num_layers, num_cols), dtype=torch.int32)

        swa = self.swa_cache_module
        paged_swa = swa.paged_cache_rows if isinstance(swa, DsV41CacheMixin) else None
        has_null_block = paged_swa.null_block if paged_swa is not None else False
        min_block = 1 if has_null_block else 0

        mapped_raw = self.token_map.index_select(0, input_ids.int())
        mapped_batch = mapped_raw.masked_fill(dead_mask, upstream.DEAD_ID)
        if self.use_slot_cache:
            if self._cache is None or slot_mapping is None:
                raise RuntimeError(
                    "NgramHashState requires initialized slot cache and slot_mapping"
                )
            slots = slot_mapping[:token_count]
            write_cache(
                self._cache, slots, mapped_batch, slots >= min_block * self.block_size
            )

        device = input_ids.device
        rows = torch.arange(token_count, dtype=torch.int32, device=device)
        query_bounds = query_start_loc.int()
        pos_i32 = positions.int()
        reqs = (rows.unsqueeze(1) >= query_bounds[1:].unsqueeze(0)).sum(
            dim=-1, dtype=torch.int32
        )
        reqs = reqs.clamp(max=lookback_token_ids.shape[0] - 1)
        first_token_idx = query_bounds.index_select(0, reqs).clamp(max=token_count - 1)
        chunk_start_pos = pos_i32.index_select(0, first_token_idx)

        shifts = torch.arange(ngram_size, dtype=torch.int32, device=device)
        past = pos_i32[:, None] - shifts
        in_chunk = past >= chunk_start_pos[:, None]
        batch_indices = (rows[:, None] - shifts).clamp(min=0).reshape(-1)
        batch_tokens = mapped_batch.index_select(0, batch_indices).view(
            token_count, ngram_size
        )

        lookback_cols = chunk_start_pos[:, None] - 1 - past
        in_window = (
            ~in_chunk & (lookback_cols >= 0) & (lookback_cols < self.lookback_depth)
        )
        reqs_col = reqs[:, None]
        lookback_idx = (
            reqs_col * lookback_token_ids.shape[1]
            + lookback_cols.clamp(0, self.lookback_depth - 1)
        ).reshape(-1)
        window_raw_ids = (
            lookback_token_ids.reshape(-1)
            .index_select(0, lookback_idx)
            .view(token_count, ngram_size)
        )
        lookback_flat = lookback_token_ids.int().clamp(min=0).reshape(-1)
        mapped_lookback = (
            self.token_map.index_select(0, lookback_flat)
            .view_as(lookback_token_ids)
            .masked_fill(lookback_dead_mask, upstream.DEAD_ID)
        )
        window_tokens = (
            mapped_lookback.reshape(-1)
            .index_select(0, lookback_idx)
            .view(token_count, ngram_size)
        )
        fallback_tokens = (
            self._lookup_slot_cache(past, reqs_col, block_table, min_block)
            if self.use_slot_cache
            else torch.full_like(window_tokens, self.pad_id)
        )
        source_tokens = torch.where(
            in_chunk,
            batch_tokens,
            torch.where(
                in_window & (window_raw_ids >= 0),
                window_tokens,
                fallback_tokens,
            ),
        )
        blocked = ((past < 0) | (source_tokens == upstream.DEAD_ID)).cumsum(
            1, dtype=torch.int32
        ) > 0
        terms = (
            source_tokens.masked_fill(blocked, self.pad_id).long()[:, None, :]
            * self.multipliers[None, :, :]
        )
        rolling = terms[:, :, 0]
        rolled_orders: list[Tensor] = []
        for order_idx in range(1, ngram_size):
            rolling = rolling ^ terms[:, :, order_idx]
            rolled_orders.append(rolling)
        rolled = torch.stack(rolled_orders, dim=2)
        hashed = (rolled[:, :, :, None] % self.primes[None]).flatten(2) + self.offsets[
            None
        ]
        return hashed.to(torch.int32)


class ParallelEngramEmbedding(upstream.ParallelEngramEmbedding):
    """TPU ``ParallelEngramEmbedding`` supporting HBM and ``/dev/shm`` offload."""

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        head_sizes: tuple[int, ...],
        block_size: int = _DEFAULT_ENGRAM_BLOCK_SIZE,
        cpu_offload: bool = False,
        dp_shared_memory: bool = False,
        use_thp: bool = False,
    ) -> None:
        if not head_sizes or any(size <= 0 for size in head_sizes):
            raise ValueError(
                f"head_sizes must be non-empty positive ints, got {head_sizes}"
            )
        if sum(head_sizes) > num_embeddings:
            raise ValueError(
                f"Sum of head_sizes ({sum(head_sizes)}) exceeds "
                f"num_embeddings ({num_embeddings})"
            )
        if block_size <= 0 or dim <= 0 or dim % block_size != 0:
            raise ValueError(
                f"dim ({dim}) must be a positive multiple of block_size ({block_size})"
            )
        host_offload = bool(cpu_offload)
        shared_mem = bool(dp_shared_memory)
        raw_dp_size = get_engram_dp_size()
        if shared_mem:
            if not host_offload:
                raise ValueError("dp_shared_memory requires cpu_offload=True")
            dp_group = get_engram_dp_group()
            if dp_group is None or raw_dp_size <= 1:
                raise ValueError(
                    f"dp_shared_memory requires an Engram DP group with size > 1, "
                    f"got {raw_dp_size}"
                )

        # NOTE(cross-boundary-contract): Call nn.Module.__init__(self) directly
        # instead of super().__init__ to bypass upstream common/engram.py:981 CUDA
        # is_uva_available() queries on TPU; dp_shared_memory sets self.dp_size = 1
        # because all local EDP ranks map the full TP head shard via /dev/shm.
        nn.Module.__init__(self)
        self.cpu_offload = host_offload
        self.host_offload = host_offload
        self.dp_shared_memory = shared_mem
        self._dp_shared_memory = shared_mem
        self.use_thp = use_thp
        self.dp_size = 1 if self.dp_shared_memory else raw_dp_size
        self.num_embeddings = num_embeddings
        self.dim = dim
        self.block_size = block_size
        self.n_hash_cols = len(head_sizes)
        self.tp_size = get_tensor_model_parallel_world_size()

        num_shards, head_rank = super()._get_shard_info()
        self.part_n_hash_cols = -(-self.n_hash_cols // num_shards)
        if (num_shards - 1) * self.part_n_hash_cols >= self.n_hash_cols:
            raise ValueError(
                f"Engram sharding leaves ranks without hash heads: "
                f"{self.n_hash_cols} heads over {num_shards} shards"
            )
        self.head_start = head_rank * self.part_n_hash_cols
        head_end = self.head_start + self.part_n_hash_cols
        vocab_start = sum(head_sizes[: self.head_start])
        self.vocab_start_idx = vocab_start
        self.vocab_end_idx = sum(head_sizes[:head_end])
        self.part_num_embeddings = self.vocab_end_idx - vocab_start
        self.peer_rows = 0

        weight, scales = self._allocate_weights()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale_inv = nn.Parameter(scales, requires_grad=False)
        weight_attrs = {
            "weight_loader": self._weight_loader,
            "engram_vocab_start": vocab_start,
        }
        for param in (self.weight, self.weight_scale_inv):
            upstream.set_weight_attrs(param, weight_attrs)
        upstream.set_weight_attrs(self.weight, {"dummy_weight_value": 1.0})
        upstream.set_weight_attrs(
            self.weight_scale_inv, {"dummy_weight_value": _DUMMY_SCALE_INV}
        )

    def _allocate_weights(self) -> tuple[Tensor, Tensor]:
        if not self.host_offload:
            return super()._allocate_weights()
        if self._dp_shared_memory:
            group = get_engram_dp_group()
            assert group is not None
            storage = TpuDPSharedEngramStorage(
                self.part_num_embeddings, self.dim, self.block_size, group
            )
            self._shared_memory = storage
            self._weight_loader = storage.load_weight
            return storage.weight, storage.weight_scale_inv
        num_rows = self.part_num_embeddings
        scale_dim = self.dim // self.block_size
        weight_cpu = torch.empty(
            num_rows, self.dim, dtype=torch.float8_e4m3fn, device="cpu"
        )
        scale_cpu = torch.empty(num_rows, scale_dim, dtype=torch.uint8, device="cpu")
        return weight_cpu, scale_cpu

    def _storage(self) -> tuple[Tensor, Tensor]:
        if self._shared_memory is not None:
            return self._shared_memory.get_views(self.weight, self.weight_scale_inv)
        return self.weight.data, self.weight_scale_inv.data

    def _select_local_heads(self, indices: Tensor) -> tuple[Tensor, Tensor]:
        start = min(self.head_start, self.n_hash_cols)
        end = min(self.head_start + self.part_n_hash_cols, self.n_hash_cols)
        selected = indices.int()[:, start:end]
        valid = (selected >= self.vocab_start_idx) & (selected < self.vocab_end_idx)
        pad = self.part_n_hash_cols - (end - start)
        if pad:
            selected = F.pad(selected, (0, pad))
            valid = F.pad(valid, (0, pad), value=False)
        rows = (selected - self.vocab_start_idx).clamp(0, self.part_num_embeddings - 1)
        return rows, valid

    def gather_raw(
        self,
        indices: Tensor,
        raw_out: Tensor,
        scale_out: Tensor,
    ) -> None:
        """Gather local heads' raw FP8 and E8M0 scale bytes into staging buffers.

        Shapes: indices=(T, n_hash_cols), raw_out=(T, part_n_hash_cols, dim),
        scale_out=(T, part_n_hash_cols, dim // block_size).
        """
        weight, scales = self._storage()
        idx_on_storage = (
            indices.to(weight.device) if indices.device != weight.device else indices
        )
        rows, valid = self._select_local_heads(idx_on_storage)
        flat_rows = rows.reshape(-1)
        # Avoid viewing full weight as uint8 before indexing: index float8 rows first.
        torch.index_select(
            weight, 0, flat_rows, out=raw_out.view(weight.dtype).view(-1, self.dim)
        )
        torch.index_select(
            scales, 0, flat_rows, out=scale_out.view(-1, scales.shape[1])
        )
        if not bool(valid.all()):
            scale_out.masked_fill_(~valid.unsqueeze(-1), _INVALID_SCALE)

    def lookup(
        self,
        indices: Tensor,
        out: Tensor,
        background: bool = False,
    ) -> None:
        """Gather and dequantize local Engram rows into ``out``."""
        del background
        if indices.shape[0] * self.part_n_hash_cols == 0:
            return
        weight, scales = self._storage()
        idx_on_storage = (
            indices.to(weight.device) if indices.device != weight.device else indices
        )
        rows, valid = self._select_local_heads(idx_on_storage)
        # Avoid viewing full weight as uint8 before indexing: on TPU HBM a
        # pre-gather .view(uint8) lowers to a full-table bitcast-convert relayout.
        raw = weight[rows].view(torch.uint8)
        scale = scales[rows].masked_fill(~valid.unsqueeze(-1), _INVALID_SCALE)
        out.copy_(dequant_fp8_rows(raw, scale, self.block_size).to(out.dtype))


class Engram(upstream.Engram):
    """TPU-adapted ``Engram`` with 1-D ``int32`` host staging and PyTorch gating."""

    def _create_embedding(
        self,
        layout: upstream.EngramLayout,
        layer_hash_index: int,
    ) -> ParallelEngramEmbedding:
        cfg = get_current_vllm_config().engram_config
        if cfg is None:
            raise ValueError("Engram requires VllmConfig.engram_config to be set")
        return ParallelEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            cpu_offload=cfg.cpu_offload,
            dp_shared_memory=bool(cfg.dp_shared_memory),
            use_thp=cfg.use_thp,
        )

    def _init_staging(self, max_tokens: int, head_dim: int) -> None:
        if self.use_sequence_parallel:
            raise ValueError("TPU Engram requires use_sequence_parallel=False")
        dp_tokens = max_tokens * self.embed_tokens.dp_size
        cols = self.embed_tokens.part_n_hash_cols
        self.staged_rows = torch.empty(dp_tokens, cols, head_dim, dtype=torch.bfloat16)
        self._prefetch_stream = None
        self._prefetch_done = None
        self._staged_raw = None
        self._active_staged: Tensor | None = None
        self._active_raw: Tensor | None = None
        self._staged_by_tokens: dict[int, tuple[Tensor, Tensor]] = {}
        self._host_ring_by_tokens: dict[int, tuple[Tensor, Tensor]] = {}
        self._host_ring_idx: dict[int, int] = {}
        if not self.embed_tokens.cpu_offload:
            return

        blocks = head_dim // self.embed_tokens.block_size
        raw_words = (cols * head_dim) // _WORD_BYTES
        scale_words = -(-(cols * blocks) // _WORD_BYTES)
        words_per_token = raw_words + scale_words
        self._scale_blocks = blocks
        self._words_per_tok = words_per_token
        self._staging_shape = (dp_tokens, cols, head_dim)
        # Avoid 2-D device staging roots: only 1-D 32-bit roots hit PJRT zero-copy H2D.
        init = torch.zeros(dp_tokens * words_per_token, dtype=torch.int32)
        init[dp_tokens * raw_words :].fill_(-1)
        self._staged_raw = init.to(self.staged_rows.device)

    def _staged_pair(self, num_tokens: int) -> tuple[Tensor, Tensor]:
        assert self._staged_raw is not None
        pair = self._staged_by_tokens.get(num_tokens)
        if pair is None:
            max_tokens, cols, head_dim = self._staging_shape
            words_per_token = self._words_per_tok
            raw_words = num_tokens * ((cols * head_dim) // _WORD_BYTES)
            if num_tokens == max_tokens:
                staged = self._staged_raw
            else:
                init = torch.zeros(num_tokens * words_per_token, dtype=torch.int32)
                init[raw_words:].fill_(-1)
                staged = init.to(self._staged_raw.device)
            view = staged.view(num_tokens, words_per_token)
            if num_tokens >= 2:
                mark_dynamic(view, 0)
            pair = (staged, view)
            self._staged_by_tokens[num_tokens] = pair
        return pair

    def is_staged(self) -> bool:
        """Whether 1-D ``int32`` host-offload staging is active."""
        return self._staged_raw is not None

    def staged_device_tensors(self) -> tuple[Tensor, ...]:
        """Active staged device buffers prepared on the current step."""
        return tuple(
            tensor
            for tensor in (self._active_staged, self._active_raw)
            if tensor is not None and tensor.numel() > 0
        )

    def _host_slot(self, num_tokens: int, raw_bytes: int, total_bytes: int) -> Tensor:
        ring = self._host_ring_by_tokens.get(num_tokens)
        if ring is None:
            buf_a = torch.zeros(total_bytes, dtype=torch.uint8, device="cpu")
            buf_b = torch.zeros(total_bytes, dtype=torch.uint8, device="cpu")
            buf_a[raw_bytes:].fill_(_INVALID_SCALE)
            buf_b[raw_bytes:].fill_(_INVALID_SCALE)
            ring = (buf_a, buf_b)
            self._host_ring_by_tokens[num_tokens] = ring
        slot_idx = self._host_ring_idx.get(num_tokens, 0)
        self._host_ring_idx[num_tokens] = slot_idx ^ 1
        return ring[slot_idx]

    def prepare_embeddings(self, hash_ids: Tensor) -> None:
        """Gather host FP8/E8M0 rows and copy into the 1-D ``int32`` device buffer."""
        num_tokens = hash_ids.shape[0]
        if self._staged_raw is not None and num_tokens <= self._staging_shape[0]:
            staged, view = self._staged_pair(num_tokens)
            if num_tokens > 0:
                _, cols, head_dim = self._staging_shape
                blocks = self._scale_blocks
                words_per_token = self._words_per_tok
                raw_bytes = num_tokens * cols * head_dim
                scale_bytes = num_tokens * cols * blocks
                host_buf = self._host_slot(
                    num_tokens,
                    raw_bytes,
                    num_tokens * words_per_token * _WORD_BYTES,
                )
                host_buf[raw_bytes + scale_bytes :] = _INVALID_SCALE
                host_raw = host_buf[:raw_bytes].view(num_tokens, cols, head_dim)
                host_scale = host_buf[raw_bytes : raw_bytes + scale_bytes].view(
                    num_tokens, cols, blocks
                )
                cast(ParallelEngramEmbedding, self.embed_tokens).gather_raw(
                    hash_ids, host_raw, host_scale
                )
                staged.copy_(host_buf.view(torch.int32), non_blocking=False)
            self._active_staged = staged
            self._active_raw = view
            return
        super().prepare_embeddings(hash_ids)

    def _ready_rows(self, num_tokens: int) -> Tensor:
        dp_size = self.embed_tokens.dp_size
        if self._staged_raw is None:
            if dp_size > 1:
                slot = upstream.engram_gathered_num_tokens()
                return _dp_gather_engram_rows(
                    self.staged_rows[: slot * dp_size], num_tokens
                )
            return self.staged_rows[:num_tokens]

        _, cols, head_dim = self._staging_shape
        blocks = self._scale_blocks
        raw_words_per_tok = (cols * head_dim) // _WORD_BYTES
        scale_words_per_tok = -(-(cols * blocks) // _WORD_BYTES)
        active = self._active_raw
        if active is None:
            fallback_tokens = (
                num_tokens
                if dp_size == 1
                else upstream.engram_gathered_num_tokens() * dp_size
            )
            _, active = self._staged_pair(fallback_tokens)
        staged_tokens = active.shape[0]
        # Avoid transposing rows before unpack: active is packed segment-major.
        by_word = active.view(raw_words_per_tok + scale_words_per_tok, staged_tokens)
        raw = _unpack_bytes(
            by_word[:raw_words_per_tok].reshape(-1),
            staged_tokens * cols * head_dim,
        ).reshape(staged_tokens, cols, head_dim)
        scale = _unpack_bytes(
            by_word[raw_words_per_tok:].reshape(-1),
            staged_tokens * cols * blocks,
        ).reshape(staged_tokens, cols, blocks)
        rows = dequant_fp8_rows(raw, scale, self.embed_tokens.block_size)
        if dp_size > 1:
            return _dp_gather_engram_rows(rows, num_tokens)
        return rows[:num_tokens]

    def embed(self, hash_ids: Tensor) -> Tensor:
        """Return dequantized ``bfloat16[num_tokens, n_hash_cols, head_dim]`` rows."""
        rows = self._ready_rows(hash_ids.shape[0])
        if self.embed_tokens.tp_size > 1:
            rows = _gather_engram_rows(rows, dim=1)
        return rows[:, : self.embed_tokens.n_hash_cols]

    def forward(
        self,
        hidden_states: Tensor,
        hash_ids: Tensor,
        token_mask: Tensor | None = None,
    ) -> Tensor:
        """Gate Engram projections into ``[num_tokens, hc_mult, dim]`` residual streams.

        Shapes: hidden_states=(T, hc_mult, dim), hash_ids=(T, n_hash_cols),
        token_mask=(T,) -> (T, hc_mult, dim) without mutating ``hidden_states``.
        """
        if hidden_states.ndim != 3 or hidden_states.shape[1:] != (
            self.hc_mult,
            self.dim,
        ):
            raise ValueError(
                f"Expected hidden_states shape (T, {self.hc_mult}, {self.dim}), "
                f"got {tuple(hidden_states.shape)}"
            )
        if token_mask is not None and token_mask.shape != (hidden_states.shape[0],):
            raise ValueError(
                f"Expected token_mask shape ({hidden_states.shape[0]},), "
                f"got {tuple(token_mask.shape)}"
            )
        if hidden_states.shape[0] == 0:
            return torch.empty_like(hidden_states)
        projected_kv = (
            self.wkv(self.embed(hash_ids).flatten(-2))
            .unflatten(-1, (self.hc_mult + 1, self.dim))
            .float()
        )
        hidden_f32 = hidden_states.float()
        keys = projected_kv[:, : self.hc_mult]
        values = projected_kv[:, self.hc_mult :]
        q_weight = self.q_weight.float()
        k_weight = self.k_weight.float()
        hidden_rms = torch.rsqrt(hidden_f32.square().mean(-1) + self.eps)
        key_rms = torch.rsqrt(keys.square().mean(-1) + self.eps)
        dot = (
            (hidden_f32 * q_weight * k_weight * keys).sum(-1)
            * hidden_rms
            * key_rms
            * (self.dim**-0.5)
        )
        gated_mag = dot.abs().clamp(min=self.clamp_value).sqrt()
        gate = torch.where(dot < 0, -gated_mag, gated_mag).sigmoid()
        if token_mask is not None:
            gate = gate * token_mask[:, None]
        return (hidden_f32 + gate.unsqueeze(-1) * values).to(hidden_states.dtype)


__all__ = [
    "Engram",
    "NgramHashState",
    "ParallelEngramEmbedding",
    "TpuDPSharedEngramStorage",
    "dequant_fp8_rows",
]
