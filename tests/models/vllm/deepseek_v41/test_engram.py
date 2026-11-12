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
"""Unit and TPU tests for DeepSeek-V4.1 Engram hashing, storage, and staging."""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from vllm.config import CacheConfig, DeviceConfig, VllmConfig
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.models.deepseek_v41.common import engram as upstream
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache
from vllm.v1.core import kv_cache_planning as kcu
from vllm.v1.kv_cache_interface import (
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)

from vllm_torchtpu.models.vllm.deepseek_v41 import engram as engram_mod
from vllm_torchtpu.models.vllm.deepseek_v41.cache import DsV41CacheMixin
from vllm_torchtpu.models.vllm.deepseek_v41.engram import (
    Engram,
    NgramHashState,
    ParallelEngramEmbedding,
    TpuDPSharedEngramStorage,
    dequant_fp8_rows,
)
from vllm_torchtpu.runner.kv_cache_dsv41 import DsV41KVCacheAllocator


class _PlainSWACache(nn.Module):
    def __init__(self, kv_cache: Any, block_size: int = 8) -> None:
        super().__init__()
        self.kv_cache = kv_cache
        self.block_size = block_size


class _MixinSWACache(DsV41CacheMixin, DeepseekV4SWACache, AttentionLayerBase):
    def __init__(self, spec: SlidingWindowMLASpec) -> None:
        nn.Module.__init__(self)
        self.spec = spec
        self.block_size = spec.block_size

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> SlidingWindowMLASpec:
        del vllm_config
        return self.spec


def _make_ngram_state(
    monkeypatch: pytest.MonkeyPatch,
    swa_module: Any | None = None,
    *,
    pad_id: int = 9,
    use_slot_cache: bool = True,
) -> NgramHashState:
    def _stub_super_init(
        self: Any, vllm_config: Any, layout: Any, swa_cache_module: Any
    ) -> None:
        del vllm_config, layout
        nn.Module.__init__(self)
        self.lookback_depth = 3
        self.block_size = 4
        self.use_slot_cache = use_slot_cache
        self.pad_id = pad_id
        self._cache = None
        self._kv_cache_ref = None
        self.swa_cache_module = swa_cache_module
        self.register_buffer(
            "token_map", torch.arange(32, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "multipliers",
            torch.tensor([[3, 5, 7, 11], [13, 17, 19, 23]], dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "primes",
            torch.tensor([[[17, 19], [23, 29], [31, 37]]] * 2, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "offsets",
            torch.tensor([[0, 20, 50, 80, 120, 160]] * 2, dtype=torch.int64),
            persistent=False,
        )

    monkeypatch.setattr(upstream.NgramHashState, "__init__", _stub_super_init)
    swa = (
        swa_module
        if swa_module is not None
        else _PlainSWACache(torch.zeros((2, 8, 16), dtype=torch.bfloat16), block_size=8)
    )
    return NgramHashState(SimpleNamespace(), SimpleNamespace(), swa)


def _make_engram_fixture_cfg(
    *,
    hidden_size: int = 32,
    head_dim: int = 32,
    num_embeddings: int = 128,
    max_ngram_size: int = 3,
    n_heads: int = 2,
) -> tuple[SimpleNamespace, upstream.EngramLayout]:
    cfg = SimpleNamespace(
        hidden_size=hidden_size,
        hc_mult=4,
        rms_norm_eps=1e-6,
        engram_layer_ids=(0,),
        engram_num_embeddings=(num_embeddings,),
        engram_max_ngram_size=max_ngram_size,
        engram_n_heads=n_heads,
        engram_head_dim=head_dim,
        engram_compressed_vocab_size=16,
        engram_pad_token_id=0,
        engram_vocab_size=10,
    )
    return cfg, upstream.EngramLayout(cfg)


def _patch_engram_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cpu_offload: bool,
    dp_shared_memory: bool = False,
    tp_size: int = 1,
    tp_rank: int = 0,
    dp_size: int = 1,
    dp_rank: int = 0,
    max_tokens: int = 8,
    has_engram_config: bool = True,
) -> SimpleNamespace:
    monkeypatch.setattr(
        engram_mod, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(upstream, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(engram_mod, "get_engram_dp_size", lambda: dp_size)

    def _dense_wkv(in_sz: int, out_sz: int, **kwargs: Any) -> nn.Linear:
        del kwargs
        lin = nn.Linear(in_sz, out_sz, bias=False, dtype=torch.bfloat16)
        nn.init.ones_(lin.weight)
        return lin

    monkeypatch.setattr(upstream, "ColumnParallelLinear", _dense_wkv)
    engram_cfg = (
        SimpleNamespace(
            cpu_offload=cpu_offload,
            dp_shared_memory=dp_shared_memory,
            use_thp=False,
        )
        if has_engram_config
        else None
    )
    vcfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
        engram_config=engram_cfg,
    )
    monkeypatch.setattr(engram_mod, "get_current_vllm_config", lambda: vcfg)
    monkeypatch.setattr(upstream, "get_current_vllm_config", lambda: vcfg)

    fake_dp = SimpleNamespace(
        world_size=dp_size,
        rank_in_group=dp_rank,
        cpu_group=None,
        broadcast_object=lambda obj: obj,
        all_gather=lambda x, dim=0: torch.cat(
            [x + rank for rank in range(dp_size)], dim=dim
        ),
    )
    monkeypatch.setattr(
        engram_mod, "get_engram_dp_group", lambda: fake_dp if dp_size > 1 else None
    )
    monkeypatch.setattr(
        upstream, "get_engram_dp_group", lambda: fake_dp if dp_size > 1 else None
    )
    return fake_dp


def _reference_ngram_hash(
    state: NgramHashState,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    dead_mask: torch.Tensor,
    lookback_token_ids: torch.Tensor,
    lookback_dead_mask: torch.Tensor,
) -> torch.Tensor:
    token_map = [int(v) for v in state.token_map.tolist()]
    multipliers = state.multipliers.tolist()
    primes = state.primes.tolist()
    offsets = state.offsets.tolist()
    pad_id = int(state.pad_id)
    lookback_depth = int(state.lookback_depth)

    num_tokens = int(input_ids.numel())
    num_layers = len(multipliers)
    max_ngram = len(multipliers[0])
    num_heads = len(primes[0][0])
    num_cols = (max_ngram - 1) * num_heads
    if num_tokens == 0:
        return torch.empty((0, num_layers, num_cols), dtype=torch.int32)

    qsl = [int(v) for v in query_start_loc.tolist()]
    pos_list = [int(v) for v in positions.tolist()]
    ids_list = [int(v) for v in input_ids.tolist()]
    dead_list = [bool(v) for v in dead_mask.tolist()]
    lb_ids = lookback_token_ids.tolist()
    lb_dead = lookback_dead_mask.tolist()

    out = torch.empty((num_tokens, num_layers, num_cols), dtype=torch.int32)
    for tok_idx in range(num_tokens):
        req_idx = 0
        for bound in qsl[1:]:
            if tok_idx >= bound:
                req_idx += 1
        req_idx = min(req_idx, len(lb_ids) - 1)
        first_idx = min(qsl[req_idx], num_tokens - 1)
        chunk_start = pos_list[first_idx]
        cur_pos = pos_list[tok_idx]

        window: list[int] = []
        is_blocked = False
        for shift in range(max_ngram):
            past_pos = cur_pos - shift
            if past_pos >= chunk_start:
                src_idx = max(0, tok_idx - shift)
                tok_val = (
                    upstream.DEAD_ID
                    if dead_list[src_idx]
                    else token_map[ids_list[src_idx]]
                )
            else:
                lb_col = chunk_start - 1 - past_pos
                if 0 <= lb_col < lookback_depth:
                    raw_lb = int(lb_ids[req_idx][lb_col])
                    if raw_lb >= 0:
                        tok_val = (
                            upstream.DEAD_ID
                            if lb_dead[req_idx][lb_col]
                            else token_map[raw_lb]
                        )
                    else:
                        tok_val = pad_id
                else:
                    tok_val = pad_id

            if past_pos < 0 or tok_val == upstream.DEAD_ID:
                is_blocked = True
            window.append(pad_id if is_blocked else tok_val)

        for layer_idx in range(num_layers):
            rolling = window[0] * int(multipliers[layer_idx][0])
            col_idx = 0
            for order_idx in range(1, max_ngram):
                rolling ^= window[order_idx] * int(multipliers[layer_idx][order_idx])
                for head_idx in range(num_heads):
                    prime = int(primes[layer_idx][order_idx - 1][head_idx])
                    offset = int(offsets[layer_idx][col_idx])
                    out[tok_idx, layer_idx, col_idx] = (rolling % prime) + offset
                    col_idx += 1
    return out


def _reference_engram_forward(
    w_fp8: torch.Tensor,
    s_u8: torch.Tensor,
    block_size: int,
    wkv_weight: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    hidden_states: torch.Tensor,
    hash_ids: torch.Tensor,
    token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[float], list[float]]:
    num_tokens, hc_mult, dim = hidden_states.shape
    n_hash_cols = hash_ids.shape[1]
    head_dim = w_fp8.shape[1]
    n_rows = w_fp8.shape[0]
    n_blocks = head_dim // block_size

    emb_bf16 = torch.zeros((num_tokens, n_hash_cols, head_dim), dtype=torch.bfloat16)
    for tok_idx in range(num_tokens):
        for col_idx in range(n_hash_cols):
            row_id = int(hash_ids[tok_idx, col_idx].item())
            if 0 <= row_id < n_rows:
                for blk_idx in range(n_blocks):
                    exp_byte = int(s_u8[row_id, blk_idx].item())
                    if exp_byte != 255:
                        lo = blk_idx * block_size
                        hi = lo + block_size
                        scale_f32 = 2.0 ** (exp_byte - 127)
                        emb_bf16[tok_idx, col_idx, lo:hi] = (
                            w_fp8[row_id, lo:hi].float() * scale_f32
                        ).to(torch.bfloat16)

    flat_emb = emb_bf16.reshape(num_tokens, n_hash_cols * head_dim)
    proj = torch.matmul(flat_emb, wkv_weight.t()).float()
    proj = proj.reshape(num_tokens, hc_mult + 1, dim)

    out = torch.empty_like(hidden_states)
    dots: list[float] = []
    key_rms_vals: list[float] = []
    for tok_idx in range(num_tokens):
        v_vec = proj[tok_idx, hc_mult]
        is_active = True if token_mask is None else bool(token_mask[tok_idx].item())
        for stream_idx in range(hc_mult):
            h_vec = hidden_states[tok_idx, stream_idx].float()
            k_vec = proj[tok_idx, stream_idx]
            h_rms = 1.0 / math.sqrt(float((h_vec * h_vec).mean().item()) + eps)
            k_rms = 1.0 / math.sqrt(float((k_vec * k_vec).mean().item()) + eps)
            key_rms_vals.append(k_rms)
            q_norm = h_vec * h_rms * q_weight[stream_idx].float()
            k_norm = k_vec * k_rms * k_weight[stream_idx].float()
            dot_val = float((q_norm * k_norm).sum().item()) / math.sqrt(dim)
            dots.append(dot_val)
            mag = math.sqrt(max(abs(dot_val), clamp_value))
            signed_mag = -mag if dot_val < 0.0 else mag
            gate = (1.0 / (1.0 + math.exp(-signed_mag))) if is_active else 0.0
            out[tok_idx, stream_idx] = (h_vec + gate * v_vec).to(hidden_states.dtype)
    return out, dots, key_rms_vals


def test_should_dequantize_fp8_rows_and_zero_invalid_scale_when_valid_or_nan() -> None:
    raw = torch.zeros((3, 64), dtype=torch.uint8)
    raw[0, :32] = torch.ones(32, dtype=torch.float8_e4m3fn).view(torch.uint8)
    raw[0, 32:] = torch.full((32,), 1.5, dtype=torch.float8_e4m3fn).view(torch.uint8)
    raw[1].fill_(0x7F)
    raw[2, :32].fill_(0xFF)
    raw[2, 32:].fill_(0xFE)
    scale = torch.tensor([[127, 128], [255, 255], [255, 126]], dtype=torch.uint8)

    deq = dequant_fp8_rows(raw, scale, block_size=32)
    assert deq.shape == (3, 64)
    assert deq.dtype == torch.bfloat16
    assert torch.all(deq[0, :32] == 1.0)
    assert torch.all(deq[0, 32:] == 3.0)
    assert not torch.isnan(deq[1]).any()
    assert torch.all(deq[1] == 0.0)
    assert not torch.isnan(deq[2, :32]).any()
    assert torch.all(deq[2, :32] == 0.0)
    assert torch.all(deq[2, 32:] == -224.0)

    empty_deq = dequant_fp8_rows(
        torch.empty((0, 32), dtype=torch.uint8),
        torch.empty((0, 1), dtype=torch.uint8),
        block_size=32,
    )
    assert empty_deq.shape == (0, 32)
    assert empty_deq.dtype == torch.bfloat16


def test_should_fail_fast_when_dequant_receives_invalid_shape_or_block_size() -> None:
    valid_raw = torch.zeros((2, 32), dtype=torch.uint8)
    valid_scale = torch.full((2, 1), 127, dtype=torch.uint8)
    with pytest.raises(ValueError, match="block_size must be positive"):
        dequant_fp8_rows(valid_raw, valid_scale, block_size=0)
    with pytest.raises(ValueError, match="divisible by block_size"):
        dequant_fp8_rows(torch.tensor(1, dtype=torch.uint8), valid_scale, block_size=32)
    with pytest.raises(ValueError, match="divisible by block_size"):
        dequant_fp8_rows(
            torch.zeros((2, 30), dtype=torch.uint8), valid_scale, block_size=32
        )
    with pytest.raises(ValueError, match="Expected scale shape"):
        dequant_fp8_rows(
            valid_raw, torch.full((2, 2), 127, dtype=torch.uint8), block_size=32
        )


def test_should_share_weights_across_edp_ranks_and_cleanup_files_when_allocating_shm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(upstream, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(upstream, "check_shm_free_space", lambda n: None)
    monkeypatch.setattr(engram_mod.dist, "barrier", lambda group=None: None)

    peer_storage_holder: dict[str, Any] = {}
    broadcast_box: list[Any] = []

    def _broadcast_rank0(obj: Any) -> Any:
        broadcast_box.append(obj)
        return obj

    def _all_gather_two_ranks(out: list[Any], val: Any, group: Any = None) -> None:
        del group
        if "peer" not in peer_storage_holder:
            peer_storage_holder["peer"] = None
            grp1 = SimpleNamespace(
                rank_in_group=1,
                world_size=2,
                cpu_group=None,
                broadcast_object=lambda _obj: broadcast_box[0],
            )
            peer_storage_holder["peer"] = TpuDPSharedEngramStorage(
                num_rows=4, dim=32, block_size=32, group=grp1
            )
        out[0] = val
        out[1] = None

    monkeypatch.setattr(engram_mod.dist, "all_gather_object", _all_gather_two_ranks)
    grp0 = SimpleNamespace(
        rank_in_group=0,
        world_size=2,
        cpu_group=None,
        broadcast_object=_broadcast_rank0,
    )
    st0 = TpuDPSharedEngramStorage(num_rows=4, dim=32, block_size=32, group=grp0)
    st1 = peer_storage_holder["peer"]

    # NamedTemporaryFile must be unlinked from tmp_path while mmap stays live.
    assert list(tmp_path.iterdir()) == []

    w0, s0 = st0.get_views(st0.weight, st0.weight_scale_inv)
    assert w0.shape == (4, 32) and s0.shape == (4, 1)

    p_w0 = nn.Parameter(st0.weight, requires_grad=False)
    p_s0 = nn.Parameter(st0.weight_scale_inv, requires_grad=False)
    upstream.set_weight_attrs(p_w0, {"engram_vocab_start": 0})
    upstream.set_weight_attrs(p_s0, {"engram_vocab_start": 0})
    src_w = (
        torch.arange(128, dtype=torch.float32).reshape(4, 32).to(torch.float8_e4m3fn)
    )
    src_s = torch.tensor([[127], [128], [126], [255]], dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    st0.load_weight(p_w0, src_w)
    st0.load_weight(p_s0, src_s)

    assert torch.equal(st1.weight.view(torch.uint8), src_w.view(torch.uint8))
    assert torch.equal(st1.weight_scale_inv, src_s.view(torch.uint8))

    with pytest.raises(RuntimeError, match="must not be replaced"):
        st0.get_views(torch.empty_like(st0.weight), st0.weight_scale_inv)


def test_should_fail_fast_and_cleanup_shm_when_storage_allocation_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(upstream, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(
        engram_mod.dist,
        "all_gather_object",
        lambda out, val, group=None: out.__setitem__(0, val),
    )
    grp0 = SimpleNamespace(
        rank_in_group=0,
        world_size=1,
        cpu_group=None,
        broadcast_object=lambda obj: obj,
    )
    with pytest.raises(ValueError, match="must be positive"):
        TpuDPSharedEngramStorage(num_rows=0, dim=32, block_size=32, group=grp0)

    monkeypatch.setattr(
        upstream,
        "check_shm_free_space",
        lambda n: (_ for _ in ()).throw(OSError("no space left")),
    )
    with pytest.raises(RuntimeError, match="creation failed on EDP rank 0"):
        TpuDPSharedEngramStorage(num_rows=4, dim=32, block_size=32, group=grp0)
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(upstream, "check_shm_free_space", lambda n: None)
    monkeypatch.setattr(
        torch.UntypedStorage,
        "from_file",
        staticmethod(
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("mmap failed"))
        ),
    )
    with pytest.raises(RuntimeError, match="initialization failed"):
        TpuDPSharedEngramStorage(num_rows=4, dim=32, block_size=32, group=grp0)
    assert list(tmp_path.iterdir()) == []


def test_should_resolve_block_size_and_guard_compile_state_when_ensuring_ngram_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _make_ngram_state(monkeypatch)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not state.ensure_cache()
    state.use_slot_cache = False
    assert state.ensure_cache()
    state.swa_cache_module = _PlainSWACache(None, block_size=8)
    assert not state.ensure_cache()
    state.use_slot_cache = True
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # Unbound None cache returns False and adopts swa.block_size without error.
    assert not state.ensure_cache()
    assert state.block_size == 8

    # Calling forward before slot cache allocation fails fast.
    with pytest.raises(RuntimeError, match="initialized slot cache"):
        state(
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.zeros(1, dtype=torch.bool),
            torch.full((1, 3), -1, dtype=torch.int32),
            torch.zeros((1, 3), dtype=torch.bool),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([[0]], dtype=torch.int32),
        )

    # 3-D cache resolves shape[1]; repeat call on identical tensor is idempotent.
    state.swa_cache_module = _PlainSWACache(
        torch.zeros((2, 8, 16), dtype=torch.bfloat16), block_size=4
    )
    assert state.ensure_cache() and state.block_size == 8
    assert state.ensure_cache()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert state.ensure_cache()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # 4-D SWA view `(num_blocks, 1, 16, dim)` must resolve shape[2] == 16, never 1.
    state.swa_cache_module = _PlainSWACache(
        torch.zeros((3, 1, 16, 32), dtype=torch.bfloat16), block_size=1
    )
    assert state.ensure_cache() and state.block_size == 16

    # Missing block_table on fallback lookup fails fast.
    with pytest.raises(RuntimeError, match="block_table"):
        state(
            torch.tensor([7], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.zeros(1, dtype=torch.bool),
            torch.full((1, 3), -1, dtype=torch.int32),
            torch.zeros((1, 3), dtype=torch.bool),
            torch.tensor([16], dtype=torch.int32),
            None,
        )

    # Invalid 1-D non-empty kv_cache or non-positive block_size fails fast.
    state.swa_cache_module = _PlainSWACache(torch.ones(8), block_size=8)
    with pytest.raises(ValueError, match=">=2D kv_cache"):
        state.ensure_cache()

    state.swa_cache_module = _PlainSWACache(torch.tensor([]), block_size=0)
    with pytest.raises(ValueError, match="block_size must be positive"):
        state.ensure_cache()

    state.swa_cache_module = _PlainSWACache(torch.tensor([]), block_size=32)
    assert not state.ensure_cache() and state.block_size == 32


def test_should_match_hashes_across_cold_prefill_warm_decode_and_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    swa = _PlainSWACache(torch.zeros((4, 1, 4, 32), dtype=torch.bfloat16), block_size=4)
    state = _make_ngram_state(monkeypatch, swa_module=swa, pad_id=9)
    assert state.ensure_cache() and state.block_size == 4

    empty_i32 = torch.empty(0, dtype=torch.int32)
    qsl_empty = torch.zeros(2, dtype=torch.int32)
    z_lb = torch.full((1, 3), -1, dtype=torch.int32)
    z_lbd = torch.zeros((1, 3), dtype=torch.bool)
    assert state(
        empty_i32, empty_i32, qsl_empty, empty_i32.bool(), z_lb, z_lbd, None, None
    ).shape == (0, 2, 6)
    assert _reference_ngram_hash(
        state, empty_i32, empty_i32, qsl_empty, empty_i32.bool(), z_lb, z_lbd
    ).shape == (0, 2, 6)

    # Cold prefill of 5 tokens across block 1 (slots 4..7) and block 2 (slot 8).
    prefill_ids = torch.tensor([2, 3, 4, 5, 6], dtype=torch.int32)
    prefill_pos = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
    prefill_qsl = torch.tensor([0, 5], dtype=torch.int32)
    prefill_dead = torch.zeros(5, dtype=torch.bool)
    prefill_slots = torch.tensor([4, 5, 6, 7, 8], dtype=torch.int32)
    bt = torch.tensor([[1, 2]], dtype=torch.int32)
    h_prefill = state(
        prefill_ids,
        prefill_pos,
        prefill_qsl,
        prefill_dead,
        z_lb,
        z_lbd,
        prefill_slots,
        bt,
    )
    assert h_prefill.shape == (5, 2, 6) and h_prefill.dtype == torch.int32

    # Warm decode at pos=5: lookback gives [6, -1, -1], so shifts 2 & 3 fall back
    # to slot cache (slots 7 & 6 -> tokens 5 & 4), matching full 6-token prefill.
    full_ids = torch.tensor([2, 3, 4, 5, 6, 7], dtype=torch.int32)
    full_pos = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32)
    full_qsl = torch.tensor([0, 6], dtype=torch.int32)
    full_dead = torch.zeros(6, dtype=torch.bool)
    h_full_ref = _reference_ngram_hash(
        state, full_ids, full_pos, full_qsl, full_dead, z_lb, z_lbd
    )
    assert torch.equal(h_prefill, h_full_ref[:5])

    h_decode = state(
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.tensor([[6, -1, -1]], dtype=torch.int32),
        z_lbd,
        torch.tensor([9], dtype=torch.int32),
        bt,
    )
    assert torch.equal(h_decode[0], h_full_ref[5])

    # Bounded replay chunk starting at replay_start=3 (pos=[3..5], lookback=[4,3,2]).
    replay_lb = torch.tensor([[4, 3, 2]], dtype=torch.int32)
    state.use_slot_cache = False
    h_replay = state(
        torch.tensor([5, 6, 7], dtype=torch.int32),
        torch.tensor([3, 4, 5], dtype=torch.int32),
        torch.tensor([0, 3], dtype=torch.int32),
        torch.zeros(3, dtype=torch.bool),
        replay_lb,
        z_lbd,
        None,
        None,
    )
    assert torch.equal(h_replay, h_full_ref[3:6])

    # Dead sentinel blocks all earlier n-gram context across the dead boundary.
    dead_seq = torch.tensor([False, True, False, False], dtype=torch.bool)
    pos_4 = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    qsl_4 = torch.tensor([0, 4], dtype=torch.int32)
    h_dead_a = state(
        torch.tensor([2, 11, 4, 5], dtype=torch.int32),
        pos_4,
        qsl_4,
        dead_seq,
        z_lb,
        z_lbd,
        None,
        None,
    )
    h_dead_b = state(
        torch.tensor([8, 11, 4, 5], dtype=torch.int32),
        pos_4,
        qsl_4,
        dead_seq,
        z_lb,
        z_lbd,
        None,
        None,
    )
    h_dead_ref = _reference_ngram_hash(
        state,
        torch.tensor([2, 11, 4, 5], dtype=torch.int32),
        pos_4,
        qsl_4,
        dead_seq,
        z_lb,
        z_lbd,
    )
    assert torch.equal(h_dead_a, h_dead_ref)
    assert torch.equal(h_dead_a[2:], h_dead_b[2:])

    # Dead lookback mask (`lookback_dead_mask=True`) blocks positive lookback token IDs.
    h_lb_dead = state(
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.tensor([[6, 5, 4]], dtype=torch.int32),
        torch.tensor([[False, True, False]], dtype=torch.bool),
        None,
        None,
    )
    h_seq_pos3_dead = _reference_ngram_hash(
        state,
        full_ids,
        full_pos,
        full_qsl,
        torch.tensor([False, False, False, True, False, False], dtype=torch.bool),
        z_lb,
        z_lbd,
    )
    assert torch.equal(h_lb_dead[0], h_seq_pos3_dead[5])
    assert not torch.equal(h_lb_dead[0], h_full_ref[5])


def test_should_skip_null_block_zero_when_mixin_bound_and_allow_when_plain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SlidingWindowMLASpec(
        block_size=4,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=256,
        dtype=torch.bfloat16,
        sliding_window=128,
        cache_dtype_str="fp8",
        alignment=512,
        model_version="deepseek_v4",
    )
    swa_mixin = _MixinSWACache(spec)
    raw_pool = torch.zeros((4, 4, 128), dtype=torch.int32)
    swa_view = raw_pool.view(4, 1, 4, 128)
    swa_mixin.bind_kv_cache(
        swa_view,
        raw_cache=raw_pool,
        layout=((4, 4, 256), torch.bfloat16, 4 * 512, 0),
    )
    assert swa_mixin.null_block is True

    # Anti-cancellation: pad_id=9 != 0 separates zeroed cache[0] from DEAD_ID->pad_id.
    state_write = _make_ngram_state(monkeypatch, swa_module=swa_mixin, pad_id=9)
    assert state_write.ensure_cache() and state_write.block_size == 4

    # 1) Write guard: writing token 15 into null_block=0 slot 3 never fills block 0.
    state_write(
        torch.tensor([15], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.full((1, 3), -1, dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
        torch.tensor([3], dtype=torch.int32),
        torch.tensor([[0]], dtype=torch.int32),
    )
    assert torch.all(raw_pool[0] == 0)

    # Positive control: plain SWA module (min_block=0) writes & reads block 0 normally.
    swa_plain = _PlainSWACache(swa_view, block_size=4)
    state_read = _make_ngram_state(monkeypatch, swa_module=swa_plain, pad_id=9)
    assert state_read.ensure_cache() and state_read.block_size == 4
    state_read(
        torch.tensor([11, 12, 13, 14, 15, 16, 17, 18], dtype=torch.int32),
        torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32),
        torch.tensor([0, 8], dtype=torch.int32),
        torch.zeros(8, dtype=torch.bool),
        torch.full((1, 3), -1, dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
        torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32),
        torch.tensor([[0, 1, 2]], dtype=torch.int32),
    )

    h_dead_oracle = _reference_ngram_hash(
        state_read,
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.tensor([[1, 1, 1]], dtype=torch.int32),
        torch.ones((1, 3), dtype=torch.bool),
    )
    h_live_block0_oracle = _reference_ngram_hash(
        state_read,
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.tensor([[14, 13, 12]], dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
    )
    h_live_block1_oracle = _reference_ngram_hash(
        state_read,
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.tensor([[18, 17, 16]], dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
    )

    h_plain_block0 = state_read(
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.full((1, 3), -1, dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
        torch.tensor([8], dtype=torch.int32),
        torch.tensor([[0, 2]], dtype=torch.int32),
    )
    assert torch.equal(h_plain_block0, h_live_block0_oracle)
    assert not torch.equal(h_plain_block0, h_dead_oracle)

    # Confirm state_write (`null_block=True`) never wrote token 15 into block 0.
    h_zero_block0_oracle = _reference_ngram_hash(
        state_write,
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.tensor([[0, 0, 0]], dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
    )
    h_slot3_15_oracle = _reference_ngram_hash(
        state_write,
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.tensor([[15, 0, 0]], dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
    )
    state_write.swa_cache_module = swa_plain
    h_write_after_unmask = state_write(
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.full((1, 3), -1, dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
        torch.tensor([8], dtype=torch.int32),
        torch.tensor([[0, 2]], dtype=torch.int32),
    )
    assert torch.equal(h_write_after_unmask, h_zero_block0_oracle)
    assert not torch.equal(h_write_after_unmask, h_slot3_15_oracle)

    # 2) Read guard: with stale non-zero tokens in physical block 0, binding `swa_mixin`
    # (`null_block=True`, `min_block=1`) must mask fallback reads on block 0 to DEAD_ID
    # (matching `h_dead_oracle`) while still reading valid block 1 (`1 >= min_block`).
    state_read.swa_cache_module = swa_mixin
    h_mixin_block0 = state_read(
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.full((1, 3), -1, dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
        torch.tensor([8], dtype=torch.int32),
        torch.tensor([[0, 2]], dtype=torch.int32),
    )
    h_mixin_block1 = state_read(
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.full((1, 3), -1, dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
        torch.tensor([8], dtype=torch.int32),
        torch.tensor([[1, 2]], dtype=torch.int32),
    )
    assert torch.equal(h_mixin_block0, h_dead_oracle)
    assert torch.equal(h_mixin_block1, h_live_block1_oracle)


def test_should_lookup_and_gather_engram_embeddings_across_hbm_cpu_shm_and_sharding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_engram_env(monkeypatch, cpu_offload=True, tp_size=1, dp_size=1)
    monkeypatch.setattr(upstream, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(upstream, "check_shm_free_space", lambda n: None)
    monkeypatch.setattr(
        engram_mod.dist,
        "all_gather_object",
        lambda out, val, group=None: out.__setitem__(0, val),
    )

    with pytest.raises(ValueError, match="head_sizes must be non-empty positive"):
        ParallelEngramEmbedding(20, 32, (), block_size=32)
    with pytest.raises(ValueError, match="head_sizes must be non-empty positive"):
        ParallelEngramEmbedding(20, 32, (10, 0), block_size=32)
    with pytest.raises(ValueError, match="exceeds num_embeddings"):
        ParallelEngramEmbedding(15, 32, (10, 10), block_size=32)
    with pytest.raises(ValueError, match="positive multiple of block_size"):
        ParallelEngramEmbedding(20, 30, (10, 10), block_size=32)
    with pytest.raises(ValueError, match="dp_shared_memory requires cpu_offload=True"):
        ParallelEngramEmbedding(
            20, 32, (10, 10), cpu_offload=False, dp_shared_memory=True
        )
    with pytest.raises(ValueError, match="Engram DP group with size > 1"):
        ParallelEngramEmbedding(
            20, 32, (10, 10), cpu_offload=True, dp_shared_memory=True
        )

    # Verify zero full-table .view(torch.uint8) relayout on lookup and gather_raw.
    emb_hbm = ParallelEngramEmbedding(
        30, 32, (10, 20), block_size=32, cpu_offload=False
    )
    emb_hbm.weight.data.fill_(1.5)
    emb_hbm.weight_scale_inv.data.fill_(127)

    orig_view = torch.Tensor.view
    full_weight_ptr = emb_hbm.weight.data_ptr()
    full_weight_numel = emb_hbm.weight.numel()
    full_table_uint8_views: list[int] = []

    def _spy_view(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if (
            self.data_ptr() == full_weight_ptr
            and self.numel() == full_weight_numel
            and args == (torch.uint8,)
        ):
            full_table_uint8_views.append(self.numel())
        return orig_view(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "view", _spy_view)
    out_empty = torch.empty((0, 2, 32), dtype=torch.bfloat16)
    emb_hbm.lookup(torch.empty((0, 2), dtype=torch.int32), out_empty)
    out_hbm = torch.empty((2, 2, 32), dtype=torch.bfloat16)
    emb_hbm.lookup(torch.tensor([[0, 12], [-1, 99]], dtype=torch.int64), out_hbm)
    assert full_table_uint8_views == []
    assert torch.all(out_hbm[0] == 1.5)
    assert torch.all(out_hbm[1] == 0.0)
    monkeypatch.setattr(torch.Tensor, "view", orig_view)

    # TP=2 rank 1 over 3 heads -> part_n_hash_cols=2, trailing head padded invalid.
    _patch_engram_env(monkeypatch, cpu_offload=True, tp_size=2, tp_rank=1, dp_size=1)
    emb_tp_pad = ParallelEngramEmbedding(
        30, 32, (8, 10, 12), block_size=32, cpu_offload=True
    )
    emb_tp_pad.weight.data.fill_(2.0)
    emb_tp_pad.weight_scale_inv.data.fill_(127)
    raw_pad = torch.empty((2, 2, 32), dtype=torch.uint8)
    scale_pad = torch.empty((2, 2, 1), dtype=torch.uint8)
    emb_tp_pad.gather_raw(
        torch.tensor([[0, 8, 18], [0, 8, 29]], dtype=torch.int32), raw_pad, scale_pad
    )
    assert torch.all(scale_pad[:, 0, :] == 127)
    assert torch.all(scale_pad[:, 1, :] == 255)
    # Tight bounds [18, 30): 17 (< vocab_start_idx) and 30 (== vocab_end_idx) invalid.
    emb_tp_pad.gather_raw(
        torch.tensor([[0, 8, 17], [0, 8, 30]], dtype=torch.int32), raw_pad, scale_pad
    )
    assert torch.all(scale_pad == 255)

    # All-valid gather_raw fast path when every head is owned and in range.
    _patch_engram_env(monkeypatch, cpu_offload=True, tp_size=1, tp_rank=0, dp_size=1)
    emb_cpu = ParallelEngramEmbedding(20, 32, (10, 10), block_size=32, cpu_offload=True)
    emb_cpu.weight.data.fill_(1.0)
    emb_cpu.weight_scale_inv.data.fill_(128)
    raw_valid = torch.empty((1, 2, 32), dtype=torch.uint8)
    scale_valid = torch.empty((1, 2, 1), dtype=torch.uint8)
    emb_cpu.gather_raw(
        torch.tensor([[2, 15]], dtype=torch.int32), raw_valid, scale_valid
    )
    assert torch.all(scale_valid == 128)

    # Work-proportional scaling: gathered staging buffer size is O(T * local_heads),
    # independent of whether total vocab has 64 rows or 65,536 rows.
    emb_large = ParallelEngramEmbedding(
        65_536, 32, (32_768, 32_768), block_size=32, cpu_offload=True
    )
    raw_large = torch.empty((1, 2, 32), dtype=torch.uint8)
    scale_large = torch.empty((1, 2, 1), dtype=torch.uint8)
    emb_large.gather_raw(
        torch.tensor([[5, 40_000]], dtype=torch.int32), raw_large, scale_large
    )
    assert (
        raw_large.nbytes == raw_valid.nbytes
        and scale_large.nbytes == scale_valid.nbytes
    )

    # Sharding leaving ranks without heads fails fast.
    _patch_engram_env(monkeypatch, cpu_offload=True, tp_size=4, tp_rank=0, dp_size=1)
    with pytest.raises(ValueError, match="leaves ranks without hash heads"):
        ParallelEngramEmbedding(20, 32, (10, 10), block_size=32, cpu_offload=True)

    # DP=2 /dev/shm mode allocates shared storage and sets dp_size=1.
    _patch_engram_env(
        monkeypatch,
        cpu_offload=True,
        dp_shared_memory=True,
        tp_size=1,
        dp_size=2,
        dp_rank=0,
    )
    emb_shm = ParallelEngramEmbedding(
        20, 32, (10, 10), block_size=32, cpu_offload=True, dp_shared_memory=True
    )
    assert emb_shm.dp_size == 1 and emb_shm.weight.shape == (20, 32)
    emb_shm.weight.data.fill_(1.5)
    emb_shm.weight_scale_inv.data.fill_(127)
    raw_shm = torch.empty((1, 2, 32), dtype=torch.uint8)
    scale_shm = torch.empty((1, 2, 1), dtype=torch.uint8)
    emb_shm.gather_raw(torch.tensor([[1, 11]], dtype=torch.int32), raw_shm, scale_shm)
    assert torch.all(scale_shm == 127)
    assert torch.all(dequant_fp8_rows(raw_shm, scale_shm, block_size=32) == 1.5)


def test_should_stage_1d_int32_ring_and_gate_mhc_streams_in_engram_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, layout = _make_engram_fixture_cfg(hidden_size=32, head_dim=32)

    _patch_engram_env(monkeypatch, cpu_offload=True, has_engram_config=False)
    with pytest.raises(ValueError, match="engram_config"):
        Engram(cfg, None, layout, 0, False, "model.layers.0.engram")

    _patch_engram_env(monkeypatch, cpu_offload=True, max_tokens=8)
    with pytest.raises(ValueError, match="use_sequence_parallel=False"):
        Engram(cfg, None, layout, 0, True, "model.layers.0.engram")

    eng_off = Engram(cfg, None, layout, 0, False, "model.layers.0.engram")
    assert eng_off.is_staged() is True
    assert eng_off.staged_device_tensors() == ()

    # Unprepared embed() uses default -1 scale initialization -> exact 0.0 rows.
    hashes_2 = torch.zeros((2, 4), dtype=torch.int32)
    uninit = eng_off.embed(hashes_2)
    assert uninit.shape == (2, 4, 32) and torch.all(uninit == 0.0)

    # Shape validation in forward.
    with pytest.raises(ValueError, match="Expected hidden_states shape"):
        eng_off(torch.ones((2, 2, 32), dtype=torch.bfloat16), hashes_2)
    with pytest.raises(ValueError, match="Expected token_mask shape"):
        eng_off(
            torch.ones((2, 4, 32), dtype=torch.bfloat16),
            hashes_2,
            token_mask=torch.ones(3, dtype=torch.bool),
        )

    # Empty token fast path & non-mutation check.
    h_empty = torch.ones((0, 4, 32), dtype=torch.bfloat16)
    assert eng_off(h_empty, hashes_2[:0]).shape == (0, 4, 32)
    eng_off.prepare_embeddings(hashes_2[:0])
    assert eng_off.staged_device_tensors() == ()

    # Build HBM reference Engram with identical weights.
    _patch_engram_env(monkeypatch, cpu_offload=False, max_tokens=8)
    eng_hbm = Engram(cfg, None, layout, 0, False, "model.layers.0.engram")
    assert eng_hbm.is_staged() is False

    gen = torch.Generator().manual_seed(2026)
    n_rows = eng_off.embed_tokens.part_num_embeddings
    w_fp8 = torch.randn((n_rows, 32), generator=gen).to(torch.float8_e4m3fn)
    s_u8 = torch.randint(124, 130, (n_rows, 1), generator=gen, dtype=torch.uint8)
    # Non-unit wkv scale ensures key_rms != 1.0 across tokens/streams.
    wkv_w = (
        torch.randn(eng_off.wkv.weight.shape, generator=gen, dtype=torch.bfloat16) * 3.5
    )
    q_w = torch.randn(eng_off.q_weight.shape, generator=gen, dtype=torch.bfloat16) * 1.5
    k_w = torch.randn(eng_off.k_weight.shape, generator=gen, dtype=torch.bfloat16) * 1.5
    for mod in (eng_off, eng_hbm):
        mod.embed_tokens.weight.data.copy_(w_fp8)
        mod.embed_tokens.weight_scale_inv.data.copy_(s_u8)
        mod.wkv.weight.data.copy_(wkv_w)
        mod.q_weight.data.copy_(q_w)
        mod.k_weight.data.copy_(k_w)

    # Multi-bucket staging (8 -> 2 -> 4 -> 2) with distinct 1-D int32 roots and
    # independent per-(token, stream) reference oracle covering +dot, -dot, and clamp.
    bucket_ptrs: dict[int, int] = {}
    all_dots: list[float] = []
    all_key_rms: list[float] = []
    for b_sz in (8, 2, 4, 2):
        h_b = torch.randint(0, n_rows, (b_sz, 4), generator=gen, dtype=torch.int32)
        emb_ref = dequant_fp8_rows(w_fp8.view(torch.uint8), s_u8, block_size=32)[h_b]
        proj_k = torch.matmul(emb_ref.reshape(b_sz, -1), wkv_w.t()).reshape(
            b_sz, 5, 32
        )[:, :4]
        x_b = torch.randn((b_sz, 4, 32), generator=gen, dtype=torch.bfloat16)
        # Stream 0 aligns with k*k_w*q_w (dot > 0), stream 1 anti-aligns (dot < 0),
        # and token 0 stream 2 is zero (dot == 0 < clamp_value).
        sign_dir = (proj_k.float() * k_w.float() * q_w.float()).to(torch.bfloat16)
        x_b[:, 0] = sign_dir[:, 0]
        x_b[:, 1] = -sign_dir[:, 1]
        x_b[0, 2] = 0.0
        x_before = x_b.clone()
        eng_off.prepare_embeddings(h_b)
        staged = eng_off.staged_device_tensors()
        assert (
            len(staged) == 2 and staged[0].ndim == 1 and staged[0].dtype == torch.int32
        )
        bucket_ptrs[b_sz] = staged[0].data_ptr()
        eng_hbm.prepare_embeddings(h_b)
        out_off = eng_off(x_b, h_b)
        out_hbm = eng_hbm(x_b, h_b)
        out_ref, step_dots, step_krms = _reference_engram_forward(
            w_fp8,
            s_u8,
            eng_off.embed_tokens.block_size,
            wkv_w,
            q_w,
            k_w,
            eng_off.eps,
            eng_off.clamp_value,
            x_b,
            h_b,
        )
        all_dots.extend(step_dots)
        all_key_rms.extend(step_krms)
        assert torch.equal(x_b, x_before)
        assert torch.equal(out_off, out_hbm)
        torch.testing.assert_close(out_off, out_ref, rtol=1e-2, atol=1e-2)
    assert min(all_dots) < -0.5 and max(all_dots) > 0.5
    assert min(all_key_rms) < 0.4
    assert bucket_ptrs[8] != bucket_ptrs[2] and bucket_ptrs[2] != bucket_ptrs[4]

    # Token mask zeroes gate on False positions so hidden_states pass through untouched.
    h4 = torch.randint(0, n_rows, (4, 4), generator=gen, dtype=torch.int32)
    x4 = torch.randn((4, 4, 32), generator=gen, dtype=torch.bfloat16)
    mask4 = torch.tensor([True, False, True, False], dtype=torch.bool)
    eng_off.prepare_embeddings(h4)
    out_masked = eng_off(x4, h4, token_mask=mask4)
    out_masked_ref, _, _ = _reference_engram_forward(
        w_fp8,
        s_u8,
        eng_off.embed_tokens.block_size,
        wkv_w,
        q_w,
        k_w,
        eng_off.eps,
        eng_off.clamp_value,
        x4,
        h4,
        token_mask=mask4,
    )
    assert torch.equal(out_masked[~mask4], x4[~mask4])
    assert not torch.equal(out_masked[mask4], x4[mask4])
    torch.testing.assert_close(out_masked, out_masked_ref, rtol=1e-2, atol=1e-2)

    # Verify clamp_value lower-bounds dot.abs() before sqrt when hidden_states == 0.
    orig_clamp = eng_off.clamp_value
    eng_off.clamp_value = 0.25
    x_zero = torch.zeros((4, 4, 32), dtype=torch.bfloat16)
    out_clamped = eng_off(x_zero, h4)
    out_clamped_ref, _, _ = _reference_engram_forward(
        w_fp8,
        s_u8,
        eng_off.embed_tokens.block_size,
        wkv_w,
        q_w,
        k_w,
        eng_off.eps,
        eng_off.clamp_value,
        x_zero,
        h4,
    )
    eng_off.clamp_value = orig_clamp
    torch.testing.assert_close(out_clamped, out_clamped_ref, rtol=1e-2, atol=1e-2)

    # NaN byte pattern (0x7F) with scale=255 on subsequent ring step yields exact 0.0.
    eng_off.embed_tokens.weight.data.view(torch.uint8).fill_(0x7F)
    eng_off.embed_tokens.weight_scale_inv.data.fill_(255)
    eng_off.prepare_embeddings(hashes_2)
    zero_emb = eng_off.embed(hashes_2)
    assert not torch.isnan(zero_emb).any() and torch.all(zero_emb == 0.0)

    # num_tokens > max_staged_tokens falls back to super().prepare_embeddings.
    hashes_overflow = torch.zeros((9, 4), dtype=torch.int32)
    with pytest.raises(AssertionError, match="engram staging buffer too small"):
        eng_off.prepare_embeddings(hashes_overflow)


@pytest.mark.parametrize("head_dim", [32, 128])
def test_should_all_gather_across_dp_and_tp_ranks_with_lane_alignment(
    monkeypatch: pytest.MonkeyPatch, head_dim: int
) -> None:
    gen = torch.Generator().manual_seed(1729 + head_dim)

    # Verify element-wise head & token ordering across both (dp=3, tp=1, cols=6) and
    # (dp=2, tp=2, cols=4) under both cpu_offload=True and cpu_offload=False.
    for dp_size, tp_size, max_ngram_size in ((3, 1, 4), (2, 2, 3)):
        cfg, layout = _make_engram_fixture_cfg(
            hidden_size=32,
            head_dim=head_dim,
            num_embeddings=256,
            max_ngram_size=max_ngram_size,
            n_heads=2,
        )
        n_hash_cols = (max_ngram_size - 1) * 2
        head_sizes = tuple(size for order in layout.primes[0] for size in order)
        total_vocab = sum(head_sizes)
        n_blocks = head_dim // 32
        full_w_fp8 = torch.randn((total_vocab, head_dim), generator=gen).to(
            torch.float8_e4m3fn
        )
        full_s_u8 = torch.randint(
            125, 130, (total_vocab, n_blocks), generator=gen, dtype=torch.uint8
        )
        full_ref_bf16 = dequant_fp8_rows(
            full_w_fp8.view(torch.uint8), full_s_u8, block_size=32
        )

        tokens_per_rank = 4
        num_tokens = 3
        head_offsets = [sum(head_sizes[:idx]) for idx in range(n_hash_cols)]
        gathered_hashes = torch.empty(
            (dp_size * tokens_per_rank, n_hash_cols), dtype=torch.int32
        )
        for tok_idx in range(dp_size * tokens_per_rank):
            for col_idx in range(n_hash_cols):
                gathered_hashes[tok_idx, col_idx] = (
                    head_offsets[col_idx]
                    + (tok_idx * 3 + col_idx * 5) % head_sizes[col_idx]
                )

        for offload in (True, False):
            shards: dict[tuple[int, int], Engram] = {}
            for tp_r in range(tp_size):
                for dp_r in range(dp_size):
                    _patch_engram_env(
                        monkeypatch,
                        cpu_offload=offload,
                        dp_shared_memory=False,
                        tp_size=tp_size,
                        tp_rank=tp_r,
                        dp_size=dp_size,
                        dp_rank=dp_r,
                        max_tokens=tokens_per_rank,
                    )
                    shard = Engram(cfg, None, layout, 0, False, "model.layers.0.engram")
                    v_lo = shard.embed_tokens.vocab_start_idx
                    v_hi = shard.embed_tokens.vocab_end_idx
                    shard.embed_tokens.weight.data.copy_(full_w_fp8[v_lo:v_hi])
                    shard.embed_tokens.weight_scale_inv.data.copy_(full_s_u8[v_lo:v_hi])
                    shards[(tp_r, dp_r)] = shard

            monkeypatch.setattr(
                upstream, "engram_gathered_num_tokens", lambda tpr=tokens_per_rank: tpr
            )
            if offload:
                # Exercise unprepared DP fallback (`active is None`, `dp_size > 1`).
                _patch_engram_env(
                    monkeypatch,
                    cpu_offload=True,
                    dp_shared_memory=False,
                    tp_size=tp_size,
                    tp_rank=0,
                    dp_size=dp_size,
                    dp_rank=0,
                    max_tokens=tokens_per_rank,
                )
                monkeypatch.setattr(
                    engram_mod,
                    "tensor_model_parallel_all_gather",
                    lambda x, dim=1, tps=tp_size: torch.cat([x] * tps, dim=dim),
                )
                assert shards[(0, 0)].embed(
                    torch.zeros((num_tokens, n_hash_cols), dtype=torch.int32)
                ).shape == (num_tokens, n_hash_cols, head_dim)

            for shard in shards.values():
                shard.prepare_embeddings(gathered_hashes)

            # Capture each rank's 128-lane padded DP collective input.
            dp_padded_inputs: dict[tuple[int, int], torch.Tensor] = {}
            monkeypatch.setattr(
                engram_mod,
                "tensor_model_parallel_all_gather",
                lambda x, dim=1, tps=tp_size: torch.cat([x] * tps, dim=dim),
            )
            for tp_r in range(tp_size):
                for dp_r in range(dp_size):
                    fake_dp = _patch_engram_env(
                        monkeypatch,
                        cpu_offload=offload,
                        dp_shared_memory=False,
                        tp_size=tp_size,
                        tp_rank=tp_r,
                        dp_size=dp_size,
                        dp_rank=dp_r,
                        max_tokens=tokens_per_rank,
                    )

                    def _capture_dp(
                        x: torch.Tensor,
                        dim: int = 0,
                        key: tuple[int, int] = (tp_r, dp_r),
                        dps: int = dp_size,
                        out_map: dict[tuple[int, int], torch.Tensor] = dp_padded_inputs,
                    ) -> torch.Tensor:
                        assert x.shape[-1] % 128 == 0
                        out_map[key] = x.clone()
                        return torch.cat([x] * dps, dim=dim)

                    fake_dp.all_gather = _capture_dp
                    shards[(tp_r, dp_r)].embed(
                        torch.zeros((num_tokens, n_hash_cols), dtype=torch.int32)
                    )

            # Verify exact DP+TP gathered output per rank against explicit loop oracle.
            for dp_r in range(dp_size):
                tp_padded_inputs: dict[int, torch.Tensor] = {}
                for tp_r in range(tp_size):
                    fake_dp = _patch_engram_env(
                        monkeypatch,
                        cpu_offload=offload,
                        dp_shared_memory=False,
                        tp_size=tp_size,
                        tp_rank=tp_r,
                        dp_size=dp_size,
                        dp_rank=dp_r,
                        max_tokens=tokens_per_rank,
                    )

                    def _dp_all_gather(
                        _x: torch.Tensor,
                        dim: int = 0,
                        tr: int = tp_r,
                        dps: int = dp_size,
                        dp_map: dict[tuple[int, int], torch.Tensor] = dp_padded_inputs,
                    ) -> torch.Tensor:
                        return torch.cat([dp_map[(tr, r)] for r in range(dps)], dim=dim)

                    fake_dp.all_gather = _dp_all_gather

                    def _capture_tp(
                        x: torch.Tensor,
                        dim: int = 1,
                        tr: int = tp_r,
                        tps: int = tp_size,
                        out_map: dict[int, torch.Tensor] = tp_padded_inputs,
                    ) -> torch.Tensor:
                        assert x.shape[-1] % 128 == 0
                        out_map[tr] = x.clone()
                        return torch.cat([x] * tps, dim=dim)

                    monkeypatch.setattr(
                        engram_mod, "tensor_model_parallel_all_gather", _capture_tp
                    )
                    got_no_tp = shards[(tp_r, dp_r)].embed(
                        torch.zeros((num_tokens, n_hash_cols), dtype=torch.int32)
                    )
                    if tp_size == 1:
                        start = dp_r * tokens_per_rank
                        expected = torch.empty(
                            (num_tokens, n_hash_cols, head_dim), dtype=torch.bfloat16
                        )
                        for tok_idx in range(num_tokens):
                            col = 0
                            for peer_dp in range(dp_size):
                                part_cols = shards[
                                    (0, peer_dp)
                                ].embed_tokens.part_n_hash_cols
                                for _ in range(part_cols):
                                    h_id = int(
                                        gathered_hashes[start + tok_idx, col].item()
                                    )
                                    expected[tok_idx, col] = full_ref_bf16[h_id]
                                    col += 1
                        assert torch.equal(got_no_tp, expected)

                if tp_size > 1:
                    for tp_r in range(tp_size):
                        fake_dp = _patch_engram_env(
                            monkeypatch,
                            cpu_offload=offload,
                            dp_shared_memory=False,
                            tp_size=tp_size,
                            tp_rank=tp_r,
                            dp_size=dp_size,
                            dp_rank=dp_r,
                            max_tokens=tokens_per_rank,
                        )

                        def _dp_all_gather_tp(
                            _x: torch.Tensor,
                            dim: int = 0,
                            tr: int = tp_r,
                            dps: int = dp_size,
                            dp_map: dict[
                                tuple[int, int], torch.Tensor
                            ] = dp_padded_inputs,
                        ) -> torch.Tensor:
                            return torch.cat(
                                [dp_map[(tr, r)] for r in range(dps)], dim=dim
                            )

                        def _tp_all_gather(
                            _x: torch.Tensor,
                            dim: int = 1,
                            tps: int = tp_size,
                            tp_map: dict[int, torch.Tensor] = tp_padded_inputs,
                        ) -> torch.Tensor:
                            return torch.cat([tp_map[t] for t in range(tps)], dim=dim)

                        fake_dp.all_gather = _dp_all_gather_tp
                        monkeypatch.setattr(
                            engram_mod,
                            "tensor_model_parallel_all_gather",
                            _tp_all_gather,
                        )
                        got = shards[(tp_r, dp_r)].embed(
                            torch.zeros((num_tokens, n_hash_cols), dtype=torch.int32)
                        )
                        start = dp_r * tokens_per_rank
                        expected = torch.empty(
                            (num_tokens, n_hash_cols, head_dim), dtype=torch.bfloat16
                        )
                        for tok_idx in range(num_tokens):
                            col = 0
                            for peer_tp in range(tp_size):
                                for peer_dp in range(dp_size):
                                    part_cols = shards[
                                        (peer_tp, peer_dp)
                                    ].embed_tokens.part_n_hash_cols
                                    for _ in range(part_cols):
                                        if col < n_hash_cols:
                                            h_id = int(
                                                gathered_hashes[
                                                    start + tok_idx, col
                                                ].item()
                                            )
                                            expected[tok_idx, col] = full_ref_bf16[h_id]
                                            col += 1
                        assert torch.equal(got, expected)

    # Fallback when get_engram_dp_group() returns None during _dp_gather_engram_rows.
    monkeypatch.setattr(engram_mod, "get_engram_dp_group", lambda: None)
    monkeypatch.setattr(
        engram_mod,
        "tensor_model_parallel_all_gather",
        lambda x, dim=1: torch.cat([x, x], dim=dim),
    )
    assert shards[(0, 0)].embed(torch.zeros((2, 4), dtype=torch.int32)).shape == (
        2,
        2,
        head_dim,
    )


def test_should_compose_dsv41_allocator_4d_swa_view_with_ngram_hash_and_engram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    swa_spec = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=512,
        dtype=torch.bfloat16,
        sliding_window=128,
        cache_dtype_str="fp8",
        alignment=512,
        model_version="deepseek_v4",
    )
    mla_spec = MLAAttentionSpec(
        block_size=32,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        tokens_per_state=1,
        cache_dtype_str="fp8",
        alignment=512,
        model_version="deepseek_v4",
        state_content_bytes=640,
    )
    swa_layer = _MixinSWACache(swa_spec)
    fwd_ctx = {"model.layers.0.attn.swa_cache": swa_layer}
    vcfg = VllmConfig(
        cache_config=CacheConfig(block_size=16),
        device_config=DeviceConfig(device="cpu"),
    )
    vcfg.cache_config.kv_cache_layout = "BLHNC"
    vcfg.compilation_config.static_forward_context = fwd_ctx

    runner = SimpleNamespace(
        vllm_config=vcfg,
        cache_config=vcfg.cache_config,
        model_config=vcfg.model_config,
        device=torch.device("cpu"),
        enforce_eager=True,
        kv_cache_raw_tensors=[],
        shared_kv_cache_layers={},
        ds_v41_zero_owner=None,
    )
    allocator = DsV41KVCacheAllocator(runner)
    raw_specs = {
        "model.layers.20.attn": mla_spec,
        "model.layers.0.attn.swa_cache": swa_spec,
    }
    prepared = allocator.prepare_kv_cache_specs(raw_specs, 16)
    groups = kcu.get_kv_cache_groups(vcfg, prepared.copy())
    bpb = (
        kcu.get_kv_cache_config_from_groups(vcfg, groups, 1 << 30)
        .kv_cache_tensors[0]
        .block_stride
    )
    kv_cfg = kcu.get_kv_cache_config_from_groups(vcfg, groups, bpb * 4)
    kv_caches: dict[str, Any] = {}
    allocator.initialize_kv_cache(kv_cfg, prepared.__getitem__, kv_caches)
    allocator.bind_paged_caches(fwd_ctx)

    assert (
        swa_layer.kv_cache.ndim == 4
        and swa_layer.kv_cache.shape[0] == 4
        and swa_layer.kv_cache.shape[2] == 16
    )
    assert (
        swa_layer.paged_cache_rows is not None and swa_layer.paged_cache_rows.null_block
    )

    hash_state = _make_ngram_state(monkeypatch, swa_module=swa_layer, pad_id=9)
    assert hash_state.ensure_cache() and hash_state.block_size == 16

    cfg, layout = _make_engram_fixture_cfg(
        hidden_size=32, head_dim=32, num_embeddings=256, max_ngram_size=4, n_heads=2
    )
    _patch_engram_env(monkeypatch, cpu_offload=True, max_tokens=18)
    engram = Engram(cfg, None, layout, 0, False, "model.layers.0.engram")
    engram.embed_tokens.weight.data.fill_(1.0)
    engram.embed_tokens.weight_scale_inv.data.fill_(127)
    engram.q_weight.data.fill_(0.5)
    engram.k_weight.data.fill_(0.5)

    # Step 1: Prefill 17 tokens crossing page boundary (block 1..2),
    # plus an inactive padded token mapped to null_block=0 slot 0.
    ids_prefill = torch.arange(1, 19, dtype=torch.int32)
    pos_prefill = torch.cat(
        [torch.arange(17, dtype=torch.int32), torch.tensor([0], dtype=torch.int32)]
    )
    qsl_prefill = torch.tensor([0, 17, 18], dtype=torch.int32)
    dead_prefill = torch.zeros(18, dtype=torch.bool)
    lb_prefill = torch.full((2, 3), -1, dtype=torch.int32)
    lbd_prefill = torch.zeros((2, 3), dtype=torch.bool)
    slots_prefill = torch.cat(
        [torch.arange(16, 33, dtype=torch.int32), torch.tensor([0], dtype=torch.int32)]
    )
    bt_prefill = torch.tensor([[1, 2], [0, 0]], dtype=torch.int32)

    h_prefill = hash_state(
        ids_prefill,
        pos_prefill,
        qsl_prefill,
        dead_prefill,
        lb_prefill,
        lbd_prefill,
        slots_prefill,
        bt_prefill,
    )
    engram.prepare_embeddings(h_prefill[:, 0, :])
    x_prefill = torch.ones((18, 4, 32), dtype=torch.bfloat16)
    y_prefill = engram(x_prefill, h_prefill[:, 0, :], token_mask=~dead_prefill)
    assert y_prefill.shape == (18, 4, 32)
    assert not torch.equal(y_prefill[:17], x_prefill[:17])

    # Step 2: Decode at pos=17 across page boundary (block 1 -> 2) with cache fallback.
    h_dec = hash_state(
        torch.tensor([19], dtype=torch.int32),
        torch.tensor([17], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.tensor([[17, -1, -1]], dtype=torch.int32),
        torch.zeros((1, 3), dtype=torch.bool),
        torch.tensor([33], dtype=torch.int32),
        torch.tensor([[1, 2]], dtype=torch.int32),
    )
    engram.prepare_embeddings(h_dec[:, 0, :])
    y_dec = engram(torch.ones((1, 4, 32), dtype=torch.bfloat16), h_dec[:, 0, :])
    assert y_dec.shape == (1, 4, 32) and torch.isfinite(y_dec).all()

    # Physical null_block=0 across all allocator root pools must remain all-zero.
    for raw_root in runner.kv_cache_raw_tensors:
        assert torch.all(raw_root[0] == 0)


@pytest.mark.tpu_test
def test_tpu_should_execute_dequant_hash_shm_hbm_and_engram_on_tpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    importlib.import_module("torch_tpu")
    dev = torch.device("tpu:0")

    raw = torch.ones((4, 64), dtype=torch.float8_e4m3fn, device=dev).view(torch.uint8)
    scale = torch.full((4, 2), 127, dtype=torch.uint8, device=dev)
    scale[3, 1] = 255
    deq = dequant_fp8_rows(raw, scale, block_size=32).cpu()
    assert deq.shape == (4, 64)
    assert deq[0].sum().item() == 64.0 and deq[3, 32:].sum().item() == 0.0

    # NgramHashState with bound DsV41CacheMixin (`null_block=True`) on TPU.
    spec = SlidingWindowMLASpec(
        block_size=8,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=256,
        dtype=torch.bfloat16,
        sliding_window=128,
        cache_dtype_str="fp8",
        alignment=512,
        model_version="deepseek_v4",
    )
    swa_tpu = _MixinSWACache(spec)
    raw_pool = torch.zeros((3, 8, 128), dtype=torch.int32, device=dev)
    swa_tpu.bind_kv_cache(
        raw_pool.view(3, 1, 8, 128),
        raw_cache=raw_pool,
        layout=((3, 8, 256), torch.bfloat16, 8 * 512, 0),
    )

    state = _make_ngram_state(monkeypatch, swa_module=swa_tpu, pad_id=9).to(dev)
    assert state.ensure_cache() and state.block_size == 8

    ids_cpu = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pos_cpu = torch.tensor([0, 1, 2, 5], dtype=torch.int32)
    qsl_cpu = torch.tensor([0, 3, 4], dtype=torch.int32)
    dead_cpu = torch.tensor([False, False, False, False])
    lb_cpu = torch.tensor([[-1, -1, -1], [4, -1, -1]], dtype=torch.int32)
    lbd_cpu = torch.zeros((2, 3), dtype=torch.bool)
    slots_tpu = torch.tensor([0, 8, 9, 10], dtype=torch.int32, device=dev)
    bt_tpu = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32, device=dev)

    h_slot_tpu = state(
        ids_cpu.to(dev),
        pos_cpu.to(dev),
        qsl_cpu.to(dev),
        dead_cpu.to(dev),
        lb_cpu.to(dev),
        lbd_cpu.to(dev),
        slots_tpu,
        bt_tpu,
    )
    assert h_slot_tpu.shape == (4, 2, 6) and h_slot_tpu.device.type == "tpu"
    assert torch.all(raw_pool[0].cpu() == 0)

    state.use_slot_cache = False
    h_noslot_tpu = state(
        ids_cpu.to(dev),
        pos_cpu.to(dev),
        qsl_cpu.to(dev),
        dead_cpu.to(dev),
        lb_cpu.to(dev),
        lbd_cpu.to(dev),
        None,
        None,
    )
    h_ref = _reference_ngram_hash(
        state, ids_cpu, pos_cpu, qsl_cpu, dead_cpu, lb_cpu, lbd_cpu
    )
    assert torch.equal(h_noslot_tpu.cpu(), h_ref)

    # Verify /dev/shm storage + 1-D int32 H2D staging + compiled Engram.forward on TPU.
    monkeypatch.setattr(upstream, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(upstream, "check_shm_free_space", lambda n: None)
    monkeypatch.setattr(
        engram_mod.dist,
        "all_gather_object",
        lambda out, val, group=None: out.__setitem__(0, val),
    )
    _patch_engram_env(
        monkeypatch,
        cpu_offload=True,
        dp_shared_memory=True,
        tp_size=1,
        dp_size=2,
        dp_rank=0,
        max_tokens=8,
    )
    cfg, layout = _make_engram_fixture_cfg(
        hidden_size=32, head_dim=32, num_embeddings=256, max_ngram_size=4, n_heads=2
    )
    eng_cpu = Engram(cfg, None, layout, 0, False, "model.layers.0.engram")
    with torch.device(dev):
        eng_tpu = Engram(cfg, None, layout, 0, False, "model.layers.0.engram")
    assert eng_tpu.is_staged() is True
    assert eng_tpu.embed_tokens.weight.device.type == "cpu"

    gen = torch.Generator(device="cpu").manual_seed(2026)
    n_rows = eng_cpu.embed_tokens.part_num_embeddings
    w_fp8 = torch.randn((n_rows, 32), generator=gen).to(torch.float8_e4m3fn)
    s_u8 = torch.randint(125, 130, (n_rows, 1), generator=gen, dtype=torch.uint8)
    s_u8[0] = 255
    wkv_w = (
        torch.randn(eng_cpu.wkv.weight.shape, generator=gen, dtype=torch.bfloat16) * 0.1
    )
    q_w = torch.randn(eng_cpu.q_weight.shape, generator=gen, dtype=torch.bfloat16)
    k_w = torch.randn(eng_cpu.k_weight.shape, generator=gen, dtype=torch.bfloat16)

    for mod, m_dev in ((eng_cpu, torch.device("cpu")), (eng_tpu, dev)):
        mod.embed_tokens.weight.data.copy_(w_fp8)
        mod.embed_tokens.weight_scale_inv.data.copy_(s_u8)
        mod.wkv.weight.data.copy_(wkv_w.to(m_dev))
        mod.q_weight.data.copy_(q_w.to(m_dev))
        mod.k_weight.data.copy_(k_w.to(m_dev))

    layer_hashes = h_ref[:, 0, :]
    h_in = torch.randn((4, 4, 32), generator=gen, dtype=torch.bfloat16)
    mask = torch.tensor([True, False, True, True], dtype=torch.bool)

    eng_cpu.prepare_embeddings(layer_hashes)
    out_cpu = eng_cpu(h_in, layer_hashes, token_mask=mask)
    out_ref, _, _ = _reference_engram_forward(
        w_fp8,
        s_u8,
        eng_cpu.embed_tokens.block_size,
        wkv_w,
        q_w,
        k_w,
        eng_cpu.eps,
        eng_cpu.clamp_value,
        h_in,
        layer_hashes,
        token_mask=mask,
    )

    eng_tpu.prepare_embeddings(layer_hashes)
    staged_tpu = eng_tpu.staged_device_tensors()
    assert (
        len(staged_tpu) == 2
        and staged_tpu[0].ndim == 1
        and staged_tpu[0].dtype == torch.int32
    )
    out_tpu = eng_tpu(h_in.to(dev), layer_hashes.to(dev), token_mask=mask.to(dev)).cpu()
    torch.testing.assert_close(out_tpu, out_cpu, rtol=1.6e-2, atol=1.6e-2)
    torch.testing.assert_close(out_tpu, out_ref, rtol=1.6e-2, atol=1.6e-2)
    assert torch.equal(out_tpu[~mask], h_in[~mask])

    # Multi-bucket (8 -> 2 -> 4 -> 2) and compiled HBM (`cpu_offload=False`) parity.
    _patch_engram_env(
        monkeypatch, cpu_offload=False, tp_size=1, dp_size=1, max_tokens=8
    )
    with torch.device(dev):
        eng_tpu_hbm = Engram(cfg, None, layout, 0, False, "model.layers.0.engram")
    eng_tpu_hbm.embed_tokens.weight.data.copy_(w_fp8.to(dev))
    eng_tpu_hbm.embed_tokens.weight_scale_inv.data.copy_(s_u8.to(dev))
    eng_tpu_hbm.wkv.weight.data.copy_(wkv_w.to(dev))
    eng_tpu_hbm.q_weight.data.copy_(q_w.to(dev))
    eng_tpu_hbm.k_weight.data.copy_(k_w.to(dev))

    eng_tpu_hbm.prepare_embeddings(layer_hashes.to(dev))
    torch.compiler.reset()
    compiled_hbm = torch.compile(
        eng_tpu_hbm, backend="tpu", fullgraph=True, dynamic=False
    )
    out_hbm_compiled = compiled_hbm(
        h_in.to(dev), layer_hashes.to(dev), token_mask=mask.to(dev)
    ).cpu()
    torch.testing.assert_close(out_hbm_compiled, out_cpu, rtol=1.6e-2, atol=1.6e-2)

    for b_sz in (8, 2, 4, 2):
        h_b = torch.randint(
            0, n_rows, (b_sz, layer_hashes.shape[1]), generator=gen, dtype=torch.int32
        )
        x_b = torch.randn((b_sz, 4, 32), generator=gen, dtype=torch.bfloat16)
        eng_cpu.prepare_embeddings(h_b)
        ref_b = eng_cpu(x_b, h_b)
        eng_tpu.prepare_embeddings(h_b)
        got_off = eng_tpu(x_b.to(dev), h_b.to(dev)).cpu()
        eng_tpu_hbm.prepare_embeddings(h_b.to(dev))
        got_hbm = eng_tpu_hbm(x_b.to(dev), h_b.to(dev)).cpu()
        torch.testing.assert_close(got_off, ref_b, rtol=1.6e-2, atol=1.6e-2)
        torch.testing.assert_close(got_hbm, ref_b, rtol=1.6e-2, atol=1.6e-2)
