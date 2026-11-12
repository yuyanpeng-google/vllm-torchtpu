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
"""Unit, allocator-composed CPU, and TPU7x parity tests for DSv4.1 model & DSpark."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn
import vllm.config.vllm as vllm_cfg_mod
import vllm.distributed.parallel_state as ps_mod
import vllm.forward_context as fc_mod
from torch._dynamo.testing import CompileCounter
from transformers import AutoTokenizer
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    EngramConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import ForwardContext
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch
from vllm.models.deepseek_v41.common import engram as upstream_engram
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.core import kv_cache_planning as kv_cache_utils
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

import vllm_torchtpu as torchtpu_root
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.custom_ops import deepseek_v41 as dsv41_ops
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
)
from vllm_torchtpu.models.vllm import deepseek_v41 as dsv41_pkg
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    ROPE_WORDS,
    ROW_WORDS,
    DecoderReplayPlan,
    DeepseekCompressor,
    DeepseekV41Attention,
    DeepseekV41DecoderLayer,
    DeepseekV41ForCausalLM,
    DeepseekV41Indexer,
    DeepseekV41Model,
    DSparkDeepseekV41ForCausalLM,
    DSparkDeepseekV41Model,
    DsV41CacheMixin,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    dspark as dspark_mod,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    model as model_mod,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    moe as moe_mod,
)
from vllm_torchtpu.models.vllm.deepseek_v41.model import (
    CedStage,
    DeepseekV41DecoderStage,
    DeepseekV41EncoderStage,
    collapse,
    mhc_post,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.utils import relayout_rope_caches
from vllm_torchtpu.utils import RpaSmemPageTableModel, TokenLookbackModel

GIB_BYTES: int = 1 << 30
MAIN_HEAD_DIM: int = 512
INDEX_HEAD_DIM: int = 128
KEYS_PER_WORD_ROW: int = 2
BF16_SHIFT_BITS: int = 16
BF16_ODD_MASK: int = -65536
FP8_E4M3_MAX: float = float(torch.finfo(torch.float8_e4m3fn).max)
EXPECTED_BARREL_EXPORTS: tuple[str, ...] = (
    "ROPE_COMPANION_DIVISOR",
    "ROPE_WORDS",
    "ROW_BYTES",
    "ROW_WORDS",
    "WORD_BYTES",
    "AttentionBackend",
    "CompressorStateCache",
    "DSparkDeepseekV41ForCausalLM",
    "DSparkDeepseekV41Model",
    "DecoderReplayPlan",
    "DeepseekCompressor",
    "DeepseekV41Attention",
    "DeepseekV41DecoderLayer",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Indexer",
    "DeepseekV41MoE",
    "DeepseekV41Model",
    "DsV41CacheMixin",
    "Engram",
    "IndexerCache",
    "NgramHashState",
    "PagedCacheRows",
    "ParallelEngramEmbedding",
    "RawCachePool",
    "SWACache",
    "TpuDPSharedEngramStorage",
    "TpuSparseAttnIndexer",
    "build_decoder_inverse_rows",
    "dequant_fp8_rows",
    "plan_decoder_replay",
    "prefix_replay_enabled",
    "publish_candidate_blocks",
    "save_compress_norm",
    "scatter_decoder_outputs",
    "sync_decoder_replay_plan",
    "write_cache",
)


@pytest.fixture
def cpu_dist_ctx(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")


class _StubCache(DsV41CacheMixin):
    def __init__(self, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix
        self.kv_cache = torch.tensor([])


class _StubAttention(nn.Module):
    def __init__(
        self,
        vllm_config: Any,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        indexer_k_cache: Any = None,
        candidate_block_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        del topk_indices_buffer, indexer_k_cache, candidate_block_buffer
        cfg = vllm_config.model_config.hf_config
        self.hidden_size = cfg.hidden_size
        self.window_size = cfg.sliding_window
        self.swa_cache_layer = _StubCache(f"{prefix}.swa")
        self.compressor_state = _StubCache(f"{prefix}.comp")
        self.indexer = SimpleNamespace(k_cache=_StubCache(f"{prefix}.idx"))
        self.wo_b = SimpleNamespace(reduce_results=True)
        self.non_causal_multi_token_decode = False
        self.dspark_block_size = 0
        self.query_block_size = 1
        self.ced_global_from_encoder = False
        self.ced_decoder = False
        self.global_kv_writes = 0
        self.forward_calls: list[int] = []

    def project_context_kv(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.ones(
            (hidden.shape[0], 512), dtype=hidden.dtype, device=hidden.device
        )

    def rotate(self, inputs: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        del positions
        return inputs

    def write_encoder_global_kv(
        self, hidden: torch.Tensor, positions: torch.Tensor
    ) -> None:
        del hidden, positions
        self.global_kv_writes += 1

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        kv_cache: Any = None,
    ) -> torch.Tensor:
        del kv_cache
        if not torch.compiler.is_compiling():
            self.forward_calls.append(positions.shape[0])
        return hidden_states


class _StubMoE(nn.Module):
    def __init__(self, vllm_config: Any, prefix: str = "") -> None:
        super().__init__()
        del prefix
        cfg = vllm_config.model_config.hf_config
        self.hidden_size = cfg.hidden_size
        self.use_native_mega_moe = False
        self.experts = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        del input_ids
        return hidden_states


class _StubEngram(nn.Module):
    def __init__(
        self,
        cfg: Any,
        quant_config: Any,
        layout: Any,
        layer_hash_index: int,
        use_sequence_parallel: bool,
        prefix: str,
    ) -> None:
        super().__init__()
        del cfg, quant_config, layout, prefix
        assert use_sequence_parallel is False
        self.layer_hash_index = layer_hash_index
        self.prepared: list[torch.Tensor] = []
        self.staged_raw: torch.Tensor | None = None
        self.active_staged: torch.Tensor | None = None
        self.active_raw: torch.Tensor | None = None

    def is_staged(self) -> bool:
        return self.staged_raw is not None

    def staged_device_tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(
            tensor
            for tensor in (self.active_staged, self.active_raw)
            if tensor is not None and tensor.numel() > 0
        )

    def prepare_embeddings(self, hashes: torch.Tensor) -> None:
        self.prepared.append(hashes)

    def forward(
        self,
        residual: torch.Tensor,
        hashes: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        del hashes, mask
        return residual + 0.5


class _StubHashState(nn.Module):
    def __init__(self, vllm_config: Any, layout: Any, swa_cache_module: Any) -> None:
        super().__init__()
        del vllm_config, layout
        self.swa_cache_module = swa_cache_module
        self.lookback_depth = 2
        self.cache_ok = True
        self.seen_lookbacks: list[torch.Tensor] = []

    def ensure_cache(self) -> bool:
        return self.cache_ok

    def dummy_hashes(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dev = ids.device if isinstance(ids.device, torch.device) else "cpu"
        return (
            torch.full((ids.shape[0], 2, 2), -1, dtype=torch.int64, device=dev),
            torch.zeros(ids.shape[0], dtype=torch.bool, device=dev),
        )

    def forward(self, ids: torch.Tensor, *args: Any) -> torch.Tensor:
        if len(args) >= 4 and isinstance(args[3], torch.Tensor):
            self.seen_lookbacks.append(args[3].clone())
        dev = ids.device if isinstance(ids.device, torch.device) else "cpu"
        return torch.zeros((ids.shape[0], 2, 2), dtype=torch.int64, device=dev)


class _StubMarkovHead(nn.Module):
    def __init__(
        self,
        vocab: int,
        draft_vocab: int,
        rank: int,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.draft_vocab = draft_vocab
        self.markov_w1 = nn.Linear(vocab, rank, bias=False, dtype=dtype)
        self.markov_w2 = nn.Linear(rank, draft_vocab, bias=False, dtype=dtype)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.ones((ids.shape[0], self.rank), dtype=torch.float32)

    def bias(self, emb: torch.Tensor, lp: Any) -> torch.Tensor:
        del lp
        return torch.zeros((emb.shape[0], self.draft_vocab), dtype=torch.float32)


class _StubReplicatedLinear(nn.Linear):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        return_bias: bool = True,
        dtype: torch.dtype | None = None,
        **_kw: Any,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, dtype=dtype)
        self.return_bias = return_bias

    def forward(self, input_tensor: torch.Tensor) -> Any:
        out = super().forward(input_tensor)
        return (out, self.bias) if self.return_bias else out


class _RealGateLinear(nn.Module):
    def __init__(self, input_size: int, output_size: int, **_kw: Any) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(input_size * 97 + output_size)
        weight = torch.randn((output_size, input_size), generator=gen) * 0.05
        self.weight = nn.Parameter(weight.bfloat16())
        self.e_score_correction_bias = None
        self.tid2eid = None

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, None]:
        return (hidden.float() @ self.weight.float().T), None


class _RealSwiGLUExperts(nn.Module):
    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        **_kw: Any,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.gate = None
        self.moe_config = SimpleNamespace(
            dp_size=1,
            pcp_size=1,
            moe_parallel_config=SimpleNamespace(use_ep=False),
        )
        self.routed_experts = SimpleNamespace(
            quant_method=SimpleNamespace(
                is_monolithic=True, supports_internal_mk=False
            ),
            custom_routing_function=None,
        )
        gen = torch.Generator().manual_seed(hidden_size * 31 + num_experts)
        w1 = torch.randn((num_experts, intermediate_size, hidden_size), generator=gen)
        w2 = torch.randn((num_experts, hidden_size, intermediate_size), generator=gen)
        self.w1 = nn.Parameter((w1 * 0.05).bfloat16())
        self.w2 = nn.Parameter((w2 * 0.05).bfloat16())

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: Any = None,
    ) -> torch.Tensor:
        del input_ids
        probs = torch.softmax(router_logits.float(), dim=-1)
        vals, idx = torch.topk(probs, self.top_k, dim=-1)
        vals = vals / vals.sum(dim=-1, keepdim=True)
        hidden_f = hidden_states.float()
        w1_f, w2_f = self.w1.float(), self.w2.float()
        out = torch.zeros_like(hidden_f)
        for k in range(self.top_k):
            expert_idx = idx[:, k]
            gate_out = torch.bmm(
                hidden_f.unsqueeze(1), w1_f[expert_idx].transpose(1, 2)
            ).squeeze(1)
            act = torch.nn.functional.silu(gate_out)
            proj = torch.bmm(
                act.unsqueeze(1), w2_f[expert_idx].transpose(1, 2)
            ).squeeze(1)
            out = out + vals[:, k : k + 1] * proj
        return out.to(hidden_states.dtype)


class _StubModelConfig:
    def __init__(
        self,
        hf_config: DeepseekV41Config,
        max_model_len: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.hf_config = hf_config
        self.hf_text_config = hf_config
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.model = "deepseek-v41"
        self.tokenizer = "deepseek-v41"
        self.trust_remote_code = False
        self.revision = None
        self.is_hybrid = False
        self.encoder_config = None
        self.disable_sliding_window = False
        self.quantization = None
        self.enforce_eager = True
        self.max_num_batched_tokens = max_model_len

    def get_sliding_window(self) -> int | None:
        return int(self.hf_config.sliding_window)

    def compute_hash(self) -> str:
        return f"dsv41-{self.hf_config.num_hidden_layers}-{self.max_model_len}"


class _RunnerTestHarness(TPUModelRunner):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        max_num_reqs: int = 4,
        max_model_len: int = 256,
    ) -> None:
        self.vllm_config = vllm_config
        self.cache_config = vllm_config.cache_config
        self.model_config = vllm_config.model_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.device = device
        self.kv_cache_dtype = torch.bfloat16
        self._unified_kv_layout = False
        self._mamba_num_blocks = None
        self._uniform_mamba_layout = False
        self.use_spmd = False
        self.enforce_eager = True
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.most_model_len = max_model_len
        self._pp_is_last = True
        self.drafter = None
        self.kv_cache_config = None
        self.kv_caches = []
        self.kv_cache_raw_tensors = []
        self.shared_kv_cache_layers = {}
        self.runner_only_attn_layers = set()
        self.block_table_cpu = torch.zeros((max_num_reqs, 8), dtype=torch.int32)
        self.attn_groups = []
        self.ds_v41_zero_owner = None
        self._pool_block_split = 1
        self._mamba_copy_plan = []
        self.bm_pool_layout = None
        self._registered_h2d_sources = set()
        self._free_h2d_sources = {}
        self._unfenced_h2d_sources = []
        self.position_ids = torch.zeros(16, dtype=torch.int32, device=device)
        self.input_batch = SimpleNamespace(block_table=[])
        self._precompile_dense_kv_cache_block_copies = MagicMock()
        self._initialize_attention_kernels = MagicMock()
        self._precompile_substitute_placeholder_token = MagicMock()
        self._precompile_mamba_state_seed_copies = MagicMock()

    def may_reinitialize_input_batch(
        self,
        kv_cache_config: KVCacheConfig,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        del kernel_block_sizes
        tables = []
        for _ in kv_cache_config.kv_cache_groups:
            cpu_buf = torch.zeros((self.max_num_reqs, 4), dtype=torch.int32)
            tables.append(
                SimpleNamespace(
                    max_num_blocks_per_req=4,
                    cpu_buf=cpu_buf,
                    get_cpu_tensor=lambda buf=cpu_buf: buf,
                )
            )
        self.input_batch = SimpleNamespace(block_table=tables)

    def zero_blocks_public(self, block_ids: list[int]) -> None:
        self._zero_block_ids(block_ids)


def _zero_hc_params(layers: nn.ModuleList) -> None:
    for raw_layer in layers:
        layer = cast(Any, raw_layer)
        layer.hc_attn_fn.data.zero_()
        layer.hc_ffn_fn.data.zero_()
        layer.hc_attn_base.data.zero_()
        layer.hc_ffn_base.data.zero_()
        layer.hc_attn_scale.data.zero_()
        layer.hc_ffn_scale.data.zero_()


def _make_stub_vllm_config(
    *,
    enable_prefix_caching: bool = False,
    swa_bounded_replay: bool = False,
    dp_size: int = 1,
    pp_size: int = 1,
    enable_ep: bool = False,
    spec_method: str | None = None,
    num_spec: int = 2,
    cand_src: int = 0,
    with_engram: bool = True,
    num_hidden_layers: int = 2,
    kv_source_layer_ids: list[int] | None = None,
) -> Any:
    hf_config = SimpleNamespace(
        hidden_size=16,
        vocab_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        n_group=1,
        n_routed_experts=8,
        num_experts_per_tok=4,
        n_shared_experts=None,
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_target_layer_ids=[1, 2],
        dspark_markov_rank=4,
        dspark_block_size=2,
        num_nextn_predict_layers=2,
        hc_mult=2,
        hc_eps=1e-4,
        hc_sinkhorn_iters=2,
        rms_norm_eps=1e-6,
        sliding_window=4,
        index_topk=4,
        candidate_source_layer_id=cand_src,
        candidate_topk_blocks=2,
        kv_source_layer_ids=[] if kv_source_layer_ids is None else kv_source_layer_ids,
        expert_dtype="fp8",
        engram_layer_ids=[0] if with_engram else [],
    )
    hf_config.engram_stub_layout = (
        SimpleNamespace(layer_ids=(0,)) if with_engram else None
    )
    spec_cfg = (
        None
        if spec_method is None
        else SimpleNamespace(
            method=spec_method,
            num_speculative_tokens=num_spec,
            draft_model_config=SimpleNamespace(hf_config=hf_config),
            use_dspark=lambda: spec_method == "dspark",
            use_dflash=lambda: False,
            use_eagle=lambda: False,
            use_eagle_block_drop=lambda: False,
            uses_draft_model=lambda: True,
        )
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, dtype=torch.float32),
        quant_config=None,
        cache_config=SimpleNamespace(
            block_size=4,
            cache_dtype="auto",
            enable_prefix_caching=enable_prefix_caching,
            swa_bounded_replay=swa_bounded_replay,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=1,
            data_parallel_size=dp_size,
            enable_expert_parallel=enable_ep,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8,
            max_num_seqs=4,
            disable_hybrid_kv_cache_manager=False,
        ),
        attention_config=SimpleNamespace(
            indexer_sparse_logits=False,
            hisparse_config=None,
        ),
        compilation_config=SimpleNamespace(
            mode=0,
            compile_sizes=[2, 4, "bad"],
            static_forward_context={},
            custom_ops=["none"],
            enabled_custom_ops=Counter(),
            disabled_custom_ops=Counter(),
        ),
        engram_config=SimpleNamespace(dp_shared_memory=True) if with_engram else None,
        speculative_config=spec_cfg,
        num_speculative_tokens=0 if spec_method is None else num_spec,
        num_lookahead_tokens=0 if spec_method is None else num_spec,
        additional_config={},
    )


def _patch_stub_submodules(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_grp = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=True,
        cpu_group=None,
    )
    for group_attr in ("_TP", "_PP", "_DP", "_EP"):
        monkeypatch.setattr(ps_mod, group_attr, dummy_grp)
    monkeypatch.setattr(vllm_cfg_mod, "_current_vllm_config", _make_stub_vllm_config())
    monkeypatch.setattr(model_mod, "get_mhc_post_op", lambda: mhc_post_torch)
    monkeypatch.setattr(model_mod, "DeepseekV41Attention", _StubAttention)
    monkeypatch.setattr(model_mod, "DeepseekV41MoE", _StubMoE)
    monkeypatch.setattr(model_mod, "Engram", _StubEngram)
    monkeypatch.setattr(model_mod, "NgramHashState", _StubHashState)
    monkeypatch.setattr(
        model_mod.upstream.EngramLayout,
        "from_config",
        classmethod(lambda cls, cfg: cfg.engram_stub_layout),
    )
    monkeypatch.setattr(
        model_mod.upstream, "can_share_engram_tables", lambda layout: True
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "gather_engram_hashes",
        lambda hashes, *, dp_shared_memory=False: hashes,
    )
    monkeypatch.setattr(
        model_mod,
        "VocabParallelEmbedding",
        lambda num_embeddings, embedding_dim, **kw: nn.Embedding(
            num_embeddings, embedding_dim
        ),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "ParallelLMHead",
        lambda num_embeddings, embedding_dim, **kw: nn.Linear(
            embedding_dim, num_embeddings, bias=False
        ),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "LogitsProcessor",
        lambda vocab_size, **kw: lambda head, hidden, **lkw: head(hidden),
    )
    monkeypatch.setattr(dspark_mod, "ReplicatedLinear", _StubReplicatedLinear)
    monkeypatch.setattr(
        dspark_mod,
        "DSparkMarkovHead",
        lambda vocab, draft_vocab, rank, **kw: _StubMarkovHead(
            vocab, draft_vocab, rank
        ),
    )
    monkeypatch.setattr(
        dspark_mod,
        "DSparkConfidenceHead",
        lambda in_dim, prefix="", **kw: nn.Linear(in_dim, 1, bias=False),
    )
    monkeypatch.setattr(
        dspark_mod,
        "LogitsProcessor",
        lambda vocab_size, **kw: lambda head, hidden, **lkw: head(hidden),
    )


@contextmanager
def _override_ctx(monkeypatch: pytest.MonkeyPatch, attn_meta: Any) -> Iterator[Any]:
    ctx = SimpleNamespace(
        attn_metadata=attn_meta,
        dp_metadata=None,
        batch_descriptor=None,
        additional_kwargs={},
    )
    with monkeypatch.context() as mp, fc_mod.override_forward_context(cast(Any, ctx)):
        mp.setattr(
            model_mod.upstream,
            "is_forward_context_available",
            fc_mod.is_forward_context_available,
        )
        mp.setattr(
            model_mod.upstream,
            "get_forward_context",
            fc_mod.get_forward_context,
        )
        yield ctx


def _cpu_rope(
    inputs: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor
) -> torch.Tensor:
    rot_dim = cos_sin_cache.shape[-1]
    cs = cos_sin_cache[positions.clamp(0, cos_sin_cache.shape[0] - 1).long()].float()
    if inputs.ndim == 3:
        cs = cs.unsqueeze(1)
    cos, sin = cs.chunk(2, dim=-1)
    cos = cos.repeat_interleave(2, dim=-1)
    sin = sin.repeat_interleave(2, dim=-1)
    tail = inputs[..., -rot_dim:].float()
    rotated = torch.stack((-tail[..., 1::2], tail[..., 0::2]), dim=-1).flatten(-2)
    out_tail = (tail * cos + rotated * sin).to(inputs.dtype)
    return torch.cat((inputs[..., :-rot_dim], out_tail), dim=-1)


def _cpu_inverse_rope_wo_a(
    attn_out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a: torch.Tensor,
    wo_a_scale: torch.Tensor,
) -> torch.Tensor:
    rot_dim = cos_sin_cache.shape[-1]
    cs = cos_sin_cache[positions.clamp(0, cos_sin_cache.shape[0] - 1).long()].float()
    cos, sin = cs.unsqueeze(1).chunk(2, dim=-1)
    cos = cos.repeat_interleave(2, dim=-1)
    sin = sin.repeat_interleave(2, dim=-1)
    tail = attn_out[..., -rot_dim:].float()
    rot_inv = torch.stack((tail[..., 1::2], -tail[..., 0::2]), dim=-1).flatten(-2)
    unrotated = torch.cat(
        (attn_out[..., :-rot_dim].float(), tail * cos + rot_inv * sin), dim=-1
    )
    num_tokens, num_heads, head_dim = unrotated.shape
    num_groups = num_heads // 8
    reduction = 8 * head_dim
    lora_rank = wo_a.shape[1] // num_groups
    x_group = unrotated.reshape(num_tokens, num_groups, reduction)
    w_group = wo_a.float().reshape(reduction, num_groups, lora_rank)
    s_group = wo_a_scale.float().reshape(1, num_groups, lora_rank)
    out = torch.einsum("tgd,dgr->tgr", x_group, w_group) * s_group
    return out.reshape(num_tokens, num_groups * lora_rank).to(attn_out.dtype)


def _ref_pack_fp8_kv_rows(latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    latent_f32 = latents.float()
    subtile3_mask = torch.arange(ROW_WORDS, device=latents.device) < 64
    s0 = latent_f32[:, :ROW_WORDS]
    s1 = latent_f32[:, ROW_WORDS : 2 * ROW_WORDS]
    s2 = latent_f32[:, 2 * ROW_WORDS : 3 * ROW_WORDS]
    s3 = latent_f32[:, 3 * ROW_WORDS : MAIN_HEAD_DIM]
    amax = torch.maximum(
        torch.maximum(s0.abs(), s1.abs()),
        torch.maximum(s2.abs(), torch.where(subtile3_mask[None, :], s3.abs(), 0.0)),
    )
    amax = torch.maximum(amax, torch.roll(amax, shifts=64, dims=1)).clamp_min(1e-12)
    exp_i32 = torch.ceil(torch.log2(amax / FP8_E4M3_MAX)).to(torch.int32)
    inv_scale = ((127 - exp_i32) << 23).view(torch.float32)

    def _q_byte(sub: torch.Tensor) -> torch.Tensor:
        return (
            (sub * inv_scale).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64)
        )

    top_byte = torch.where(
        subtile3_mask[None, :],
        _q_byte(s3),
        (exp_i32 + 127).clamp(0, 255).to(torch.int64),
    )
    nope_i64 = _q_byte(s0) | (_q_byte(s1) << 8) | (_q_byte(s2) << 16) | (top_byte << 24)
    nope_i32 = nope_i64.to(torch.uint32).view(torch.int32)

    tail_u16 = (
        latents.bfloat16()[:, 3 * ROW_WORDS : MAIN_HEAD_DIM]
        .view(torch.uint16)
        .to(torch.int64)
    )
    rope_low_u16 = torch.roll(tail_u16, shifts=64, dims=1)[:, :ROPE_WORDS]
    rope_high_u16 = torch.roll(tail_u16, shifts=32, dims=1)[:, :ROPE_WORDS]
    rope_i32 = (rope_low_u16 | (rope_high_u16 << 16)).to(torch.uint32).view(torch.int32)
    return nope_i32, rope_i32


def _dequantize_packed_fp8_row(
    nope_words: torch.Tensor, rope_quarter: torch.Tensor
) -> torch.Tensor:
    u32 = nope_words.numpy().astype(np.uint32)
    top_byte = (u32 >> 24) & 0xFF
    rolled = np.roll(top_byte, 64, axis=-1)
    lane_ids = np.arange(ROW_WORDS, dtype=np.int32)
    scale_u8 = np.where(lane_ids < 64, rolled, top_byte).astype(np.uint8)
    scale_f32 = np.exp2(scale_u8.astype(np.float32) - 127.0)
    slabs: list[np.ndarray] = []
    for slab in range(3):
        b = ((u32 >> (8 * slab)) & 0xFF).astype(np.uint8)
        fp8 = torch.from_numpy(b.copy()).view(torch.float8_e4m3fn).float().numpy()
        slabs.append(fp8 * scale_f32)
    tail_b = top_byte[..., :64].astype(np.uint8)
    tail_fp8 = torch.from_numpy(tail_b.copy()).view(torch.float8_e4m3fn).float().numpy()
    slabs.append(tail_fp8 * scale_f32[..., :64])
    r_u32 = rope_quarter.numpy().astype(np.uint32)
    r_lo = torch.from_numpy(((r_u32 & 0xFFFF) << 16).astype(np.int32)).view(
        torch.float32
    )
    r_hi = torch.from_numpy((r_u32 & 0xFFFF0000).astype(np.int32)).view(torch.float32)
    rope_f32 = torch.cat((r_lo, r_hi), dim=-1).numpy()
    slabs.append(rope_f32)
    return torch.from_numpy(np.concatenate(slabs, axis=-1)).float()


def _unpack_split_bf16_keys(words: torch.Tensor) -> torch.Tensor:
    keys_words = words.reshape(-1, INDEX_HEAD_DIM // 2)
    even = (keys_words << BF16_SHIFT_BITS).view(torch.float32).to(torch.bfloat16)
    odd = (keys_words & BF16_ODD_MASK).view(torch.float32).to(torch.bfloat16)
    return torch.cat((even, odd), dim=-1).float()


def _ref_paged_indexer_topk(
    query: torch.Tensor,
    weights: torch.Tensor,
    k_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    topk: int,
    candidate_indices: torch.Tensor | None = None,
    compress_ratio: int = 1,
) -> torch.Tensor:
    num_tokens = query.shape[0]
    page_rows = k_pool.shape[1]
    keys_per_page = KEYS_PER_WORD_ROW * page_rows
    pool_keys = _unpack_split_bf16_keys(k_pool).view(
        k_pool.shape[0], keys_per_page, INDEX_HEAD_DIM
    )
    out = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=query.device)
    for s_idx in range(seq_lens.shape[0]):
        start = int(cu_q_lens[s_idx].item())
        end = int(cu_q_lens[s_idx + 1].item())
        q_len = end - start
        if q_len <= 0:
            continue
        seq_len = int(seq_lens[s_idx].item())
        ctx_base = seq_len - q_len
        for row_i in range(start, end):
            pos = ctx_base + (row_i - start)
            num_valid = (pos + 1) // compress_ratio
            if candidate_indices is not None:
                cands = candidate_indices[row_i].tolist()
                valid_pos = [c for c in cands if 0 <= c < num_valid]
            else:
                valid_pos = list(range(num_valid))
            if not valid_pos:
                continue
            kp_t = torch.tensor(valid_pos, dtype=torch.int64)
            page_cols = kp_t // keys_per_page
            in_pages = kp_t % keys_per_page
            phys_pages = block_tables[s_idx, page_cols].long()
            k_mat = pool_keys[phys_pages, in_pages]
            q_row = query[row_i].float()
            w_row = weights[row_i].float().squeeze(-1)
            scores = (torch.relu(q_row @ k_mat.T) * w_row[:, None]).sum(dim=0)
            scored = sorted(
                zip(scores.tolist(), valid_pos, strict=True),
                key=lambda pair: (-pair[0], pair[1]),
            )
            chosen = [kp for _, kp in scored[:topk]]
            out[row_i, : len(chosen)] = torch.tensor(
                chosen, dtype=torch.int32, device=query.device
            )
    return out


def _ref_gather_sparse_fp8_kv(
    kv_pool: torch.Tensor,
    rope_pool: torch.Tensor,
    topk_indices: torch.Tensor,
    block_tables: torch.Tensor,
    cu_q_lens: torch.Tensor,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, topk = topk_indices.shape
    nope_out = torch.zeros(
        (num_tokens, topk, ROW_WORDS), dtype=torch.int32, device=kv_pool.device
    )
    rope_out = torch.zeros(
        (num_tokens, topk // 4, ROW_WORDS), dtype=torch.int32, device=rope_pool.device
    )
    num_seqs, table_width = block_tables.shape
    rope_flat = rope_pool.reshape(-1, ROPE_WORDS)
    for s_idx in range(num_seqs):
        start = int(cu_q_lens[s_idx].item())
        end = int(cu_q_lens[s_idx + 1].item())
        for tok in range(start, end):
            for k in range(topk):
                idx = int(topk_indices[tok, k].item())
                if idx < 0:
                    continue
                col = idx // page_size
                if col >= table_width:
                    continue
                phys_page = int(block_tables[s_idx, col].item())
                if phys_page < 0 or phys_page >= kv_pool.shape[0]:
                    continue
                in_page = idx % page_size
                nope_out[tok, k] = kv_pool[phys_page, in_page]
                q_row = k // 4
                q_off = (k % 4) * ROPE_WORDS
                phys_slot = phys_page * page_size + in_page
                rope_out[tok, q_row, q_off : q_off + ROPE_WORDS] = rope_flat[phys_slot]
    return nope_out, rope_out


def _ref_sparse_mla_swa_attention(
    q: torch.Tensor,
    gathered_nope: torch.Tensor,
    gathered_rope: torch.Tensor,
    topk_indices: torch.Tensor,
    attention_sinks: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    sm_scale: float,
    swa_window: int,
    swa_kv: torch.Tensor | None = None,
    kv_compress_ratio: int = 1,
    swa_min_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens, num_heads, head_dim = q.shape
    num_seqs = seq_lens.shape[0]
    out = torch.zeros((num_tokens, num_heads, head_dim), dtype=torch.bfloat16)
    if num_seqs == 0:
        return out
    swa_width = (
        0 if swa_kv is None else (swa_window if swa_kv.ndim == 2 else swa_kv.shape[1])
    )
    for s_idx in range(num_seqs):
        q_start = int(cu_q_lens[s_idx].item())
        q_end = int(cu_q_lens[s_idx + 1].item())
        if q_end <= q_start:
            continue
        seq_len = int(seq_lens[s_idx].item())
        min_pos = 0 if swa_min_pos is None else max(0, int(swa_min_pos[s_idx].item()))
        for tok in range(q_start, q_end):
            pos = seq_len - (q_end - tok)
            keys: list[torch.Tensor] = []
            if swa_kv is not None and swa_window > 0 and swa_width > 0:
                if swa_kv.ndim == 2:
                    delta = tok - q_start
                    prefix_rows = swa_kv[: num_seqs * swa_width]
                    current_rows = swa_kv[num_seqs * swa_width :]
                    base_pos = pos - swa_width + 1
                    hist_keep = max(0, swa_width - (delta + 1))
                    seq_prefix = prefix_rows[
                        s_idx * swa_width + (swa_width - hist_keep) : (s_idx + 1)
                        * swa_width
                    ]
                    curr_start = max(q_start, tok - swa_width + 1)
                    seq_curr = current_rows[curr_start : tok + 1]
                    win_keys = torch.cat((seq_prefix, seq_curr), dim=0)
                    win_pos = torch.arange(base_pos, pos + 1, dtype=torch.int64)
                    if win_keys.shape[0] < win_pos.shape[0]:
                        pad_n = win_pos.shape[0] - win_keys.shape[0]
                        win_keys = torch.cat(
                            (
                                torch.zeros((pad_n, head_dim), dtype=win_keys.dtype),
                                win_keys,
                            ),
                            dim=0,
                        )
                    valid_swa = (win_pos >= min_pos) & (win_pos <= pos)
                else:
                    base_pos = max(0, pos - swa_width + 1)
                    win_keys = swa_kv[tok]
                    win_pos = torch.arange(
                        base_pos, base_pos + swa_width, dtype=torch.int64
                    )
                    valid_swa = (win_pos >= min_pos) & (win_pos <= pos)
                if valid_swa.any():
                    keys.append(win_keys[valid_swa].float())
            max_comp = (pos + 1) // kv_compress_ratio
            c_idx_row = topk_indices[tok]
            valid_c = (c_idx_row >= 0) & (c_idx_row < max_comp)
            if valid_c.any():
                k_idx_valid = torch.nonzero(valid_c, as_tuple=False).squeeze(-1)
                q_rows = k_idx_valid // 4
                q_offs = (k_idx_valid % 4) * ROPE_WORDS
                rope_cols = q_offs[:, None] + torch.arange(
                    ROPE_WORDS, dtype=torch.int64
                )
                keys.append(
                    _dequantize_packed_fp8_row(
                        gathered_nope[tok, k_idx_valid],
                        gathered_rope[tok][q_rows[:, None], rope_cols],
                    )
                )
            if keys:
                all_k = torch.cat(keys, dim=0)
                logits = (q[tok].float() @ all_k.T) * sm_scale
                all_logits = torch.cat(
                    (logits, attention_sinks.float().unsqueeze(1)), dim=1
                )
                probs = torch.softmax(all_logits, dim=1)
                out[tok] = (probs[:, :-1] @ all_k).to(torch.bfloat16)
    return out


def _install_stub_dsv41_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    def _write(
        bank: torch.Tensor,
        updates: torch.Tensor,
        slots: torch.Tensor,
        *,
        after: torch.Tensor | None = None,
        page_tokens: int = 16,
    ) -> torch.Tensor:
        del after, page_tokens
        out = bank.clone()
        sub = out.view(-1, updates.shape[1])
        loc = slots.long()
        valid = (loc >= 0) & (loc < sub.shape[0])
        sub[loc[valid]] = updates[valid]
        return out

    def _gather_rows(pool: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        pool_2d = pool.reshape(-1, ROW_WORDS)
        valid = (idx >= 0) & (idx < pool_2d.shape[0])
        safe = idx.masked_fill(~valid, 0).long()
        return pool_2d.index_select(0, safe).masked_fill(~valid.unsqueeze(-1), 0)

    def _gather_swa(
        pool: torch.Tensor,
        page_ids: torch.Tensor,
        phase_rows: torch.Tensor,
        *,
        window_rows: int,
        rows_per_page: int,
        page_row_stride: int,
        page_row_offset: int = 0,
    ) -> torch.Tensor:
        pool_2d = pool.reshape(-1, ROW_WORDS)
        num_seqs = page_ids.shape[0]
        win_iota = torch.arange(window_rows, dtype=torch.int64, device=pool.device)
        rel_rows = phase_rows.to(torch.int64)[:, None] + win_iota[None, :]
        p_col = rel_rows // rows_per_page
        in_page = rel_rows % rows_per_page
        pids = page_ids.to(torch.int64).gather(1, p_col)
        valid = pids >= 0
        phys = (pids.clamp_min(0) * page_row_stride + page_row_offset + in_page).clamp(
            0, pool_2d.shape[0] - 1
        )
        out = pool_2d[phys.reshape(-1)].reshape(num_seqs, window_rows, ROW_WORDS)
        return out.masked_fill(~valid.unsqueeze(-1), 0x7FC07FC0)

    monkeypatch.setattr(
        dsv41_ops.cache_op, "dsv41_write_sub_rows", torch.compiler.disable(_write)
    )
    monkeypatch.setattr(
        dsv41_ops.cache_op,
        "dsv41_pack_fp8_kv_rows",
        torch.compiler.disable(_ref_pack_fp8_kv_rows),
    )
    monkeypatch.setattr(
        dsv41_ops.cache_op,
        "dsv41_gather_cache_rows",
        torch.compiler.disable(_gather_rows),
    )
    monkeypatch.setattr(
        dsv41_ops.swa_window_op,
        "dsv41_gather_swa_windows",
        torch.compiler.disable(_gather_swa),
    )
    monkeypatch.setattr(
        dsv41_ops.indexer_op,
        "dsv41_paged_indexer_topk",
        torch.compiler.disable(_ref_paged_indexer_topk),
    )
    monkeypatch.setattr(
        dsv41_ops.attention_op,
        "dsv41_gather_sparse_fp8_kv",
        torch.compiler.disable(_ref_gather_sparse_fp8_kv),
    )
    monkeypatch.setattr(
        dsv41_ops.attention_op,
        "dsv41_sparse_mla_swa_attention",
        torch.compiler.disable(_ref_sparse_mla_swa_attention),
    )


@pytest.fixture
def stub_dsv41_ops(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    _install_stub_dsv41_ops(monkeypatch)
    yield


def _make_real_dsv41_vllm_config(
    *,
    num_hidden_layers: int = 4,
    num_nextn_predict_layers: int = 1,
    compress_ratios: list[int] | None = None,
    kv_source_layer_ids: list[int] | None = None,
    index_source_layer_ids: list[int] | None = None,
    candidate_source_layer_id: int = 1,
    dspark_target_layer_ids: list[int] | None = None,
    sliding_window: int = 32,
    block_size: int = 16,
    hidden_size: int = 64,
    vocab_size: int = 64,
    num_attention_heads: int = 8,
    o_groups: int = 1,
    o_lora_rank: int = 128,
    max_model_len: int = 256,
    max_num_batched_tokens: int = 64,
    num_speculative_tokens: int = 5,
    engram_layer_ids: list[int] | None = None,
    swa_bounded_replay: bool = True,
    enable_prefix_caching: bool = True,
) -> VllmConfig:
    ratios = (
        [0, 2, 1, 1] + [0] * num_nextn_predict_layers
        if compress_ratios is None
        else list(compress_ratios)
    )
    engram_ids = [] if engram_layer_ids is None else list(engram_layer_ids)
    extra_kwargs: dict[str, Any] = {}
    if engram_ids:
        extra_kwargs = {
            "engram_layer_ids": engram_ids,
            "engram_num_embeddings": [256] * len(engram_ids),
            "engram_max_ngram_size": 3,
            "engram_n_heads": 2,
            "engram_head_dim": 32,
            "engram_compressed_vocab_size": 16,
            "engram_pad_token_id": 0,
            "engram_vocab_size": 10,
            "engram_kernel_size": 2,
        }
    hf_cfg = DeepseekV41Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_attention_heads,
        n_routed_experts=4,
        n_shared_experts=None,
        num_experts_per_tok=2,
        kv_lora_rank=448,
        q_lora_rank=32,
        o_lora_rank=o_lora_rank,
        o_groups=o_groups,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=64,
        head_dim=512,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=16,
        sliding_window=sliding_window,
        max_position_embeddings=max(256, max_model_len),
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        compress_rope_theta=10000.0,
        candidate_source_layer_id=candidate_source_layer_id,
        candidate_block_size=4,
        candidate_topk_blocks=4,
        hc_mult=4,
        hc_eps=1e-4,
        hc_sinkhorn_iters=2,
        num_nextn_predict_layers=num_nextn_predict_layers,
        text_config={"rope_scaling": {"rope_type": "default"}},
        **extra_kwargs,
    )
    hf_cfg.compress_ratios = ratios
    hf_cfg.kv_source_layer_ids = (
        [1, 2] if kv_source_layer_ids is None else list(kv_source_layer_ids)
    )
    hf_cfg.index_source_layer_ids = (
        [1, 2, 3] if index_source_layer_ids is None else list(index_source_layer_ids)
    )
    hf_cfg.dspark_n_routed_experts = 4
    hf_cfg.dspark_num_experts_per_tok = 2
    hf_cfg.dspark_target_layer_ids = (
        [2, 3] if dspark_target_layer_ids is None else list(dspark_target_layer_ids)
    )
    hf_cfg.dspark_markov_rank = 4
    hf_cfg.dspark_block_size = num_speculative_tokens
    hf_cfg.expert_dtype = "fp8"
    hf_cfg.swiglu_limit = None
    hf_cfg.norm_topk_prob = True
    hf_cfg.num_hash_layers = 0

    cache_cfg = CacheConfig(
        block_size=block_size,
        cache_dtype="fp8",
        enable_prefix_caching=enable_prefix_caching,
        swa_bounded_replay=swa_bounded_replay,
    )
    cache_cfg.kv_cache_layout = "BLHNC"
    vcfg = VllmConfig(
        cache_config=cache_cfg,
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(sparse_mla_prefill_workspace_factor=5),
    )
    vcfg.model_config = cast(Any, _StubModelConfig(hf_cfg, max_model_len))
    vcfg.engram_config = (
        EngramConfig(cpu_offload=False, dp_shared_memory=False) if engram_ids else None
    )
    vcfg.scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        is_encoder_decoder=False,
    )
    vcfg.compilation_config.mode = 0
    vcfg.compilation_config.compile_sizes = [16, 32, 64]
    vcfg.speculative_config = cast(
        Any,
        SimpleNamespace(
            method="dspark",
            num_speculative_tokens=num_speculative_tokens,
            draft_model_config=SimpleNamespace(hf_config=hf_cfg),
            use_dspark=lambda: True,
            use_dflash=lambda: False,
            use_eagle=lambda: False,
            use_eagle_block_drop=lambda: False,
            uses_draft_model=lambda: True,
            compute_hash=lambda: f"dspark-{num_speculative_tokens}",
        ),
    )
    return vcfg


def _patch_real_cpu_layers(
    monkeypatch: pytest.MonkeyPatch, *, patch_ops: bool = True
) -> None:
    monkeypatch.setattr(
        upstream_engram,
        "build_compressed_token_map",
        lambda _tok: (np.arange(64, dtype=np.int32) % 16, 16),
    )
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: object()),
    )
    monkeypatch.setattr(moe_mod, "GateLinear", _RealGateLinear)
    monkeypatch.setattr(moe_mod, "FusedMoEFactory", _RealSwiGLUExperts)
    monkeypatch.setattr(moe_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(moe_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        model_mod,
        "VocabParallelEmbedding",
        lambda n, d, **kw: nn.Embedding(n, d, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "ParallelLMHead",
        lambda n, d, **kw: nn.Linear(d, n, bias=False, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "LogitsProcessor",
        lambda v, **kw: lambda head, hidden, **lkw: head(hidden),
    )
    monkeypatch.setattr(
        dspark_mod,
        "ReplicatedLinear",
        lambda in_f, out_f, bias=True, **kw: _StubReplicatedLinear(
            in_f, out_f, bias=bias, dtype=torch.bfloat16, **kw
        ),
    )
    monkeypatch.setattr(
        dspark_mod,
        "DSparkMarkovHead",
        lambda vocab, draft_vocab, rank, **kw: _StubMarkovHead(
            vocab, draft_vocab, rank, dtype=torch.bfloat16
        ),
    )
    monkeypatch.setattr(
        dspark_mod,
        "DSparkConfidenceHead",
        lambda in_dim, prefix="", **kw: nn.Linear(
            in_dim, 1, bias=False, dtype=torch.bfloat16
        ),
    )
    monkeypatch.setattr(
        dspark_mod,
        "LogitsProcessor",
        lambda v, **kw: lambda head, hidden, **lkw: head(hidden),
    )
    if patch_ops:
        orig_mm = torch.mm
        monkeypatch.setattr(
            torch,
            "mm",
            lambda a, b, *, out_dtype=None, **kw: (
                orig_mm(a.to(out_dtype), b.to(out_dtype), **kw)
                if out_dtype is not None
                else orig_mm(a, b, **kw)
            ),
        )
        monkeypatch.setattr(model_mod, "get_mhc_post_op", lambda: mhc_post_torch)
        for cls in (DeepseekCompressor, DeepseekV41Indexer, DeepseekV41Attention):
            monkeypatch.setattr(cls, "kv_rope_op", property(lambda _s: _cpu_rope))
        monkeypatch.setattr(
            DeepseekV41Attention,
            "o_proj_op",
            property(lambda _s: _cpu_inverse_rope_wo_a),
        )


def _seed_model_params(module: nn.Module, seed: int, dev: torch.device) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("weight_scale_inv"):
                param.data.fill_(127)
                continue
            if not param.is_floating_point():
                continue
            if name.endswith("attn_sink"):
                vals = torch.linspace(-1.5, 0.5, param.numel(), dtype=param.dtype)
                param.data.copy_(vals.reshape(param.shape).to(dev))
            elif name.endswith("norm.weight"):
                param.data.fill_(1.0)
            elif "embed_tokens" in name:
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                param.data.copy_(vals.to(dtype=param.dtype, device=dev))
            else:
                vals = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                param.data.copy_((vals * 0.05).to(dtype=param.dtype, device=dev))


def test_should_export_all_public_dsv41_symbols_and_isolate_runner_imports() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    pkg_dir = repo_root / "src/vllm_torchtpu/models/vllm/deepseek_v41"

    assert set(dsv41_pkg.__all__) == set(EXPECTED_BARREL_EXPORTS)
    for symbol in EXPECTED_BARREL_EXPORTS:
        assert hasattr(dsv41_pkg, symbol), f"Missing barrel export: {symbol}"

    for rel_path in (
        pkg_dir / "__init__.py",
        pkg_dir / "model.py",
        pkg_dir / "dspark.py",
        Path(__file__).resolve(),
    ):
        source = rel_path.read_text(encoding="utf-8")
        assert ("pragma: " + "no cover") not in source
        v4_pkg = "deepseek" + "_v4"
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert v4_pkg not in alias.name.split(".")
                    if rel_path.parent == pkg_dir:
                        assert not alias.name.startswith(("jax", "pallas"))
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert v4_pkg not in node.module.split(".")
                if rel_path.parent == pkg_dir:
                    assert not node.module.startswith(("jax", "pallas"))
        if rel_path.parent == pkg_dir:
            assert ("NativeCache" + "View") not in source

    src_root = repo_root / "src"
    visited: set[str] = set()
    queue = [
        "vllm_torchtpu.runner.kv_cache_dsv41",
        "vllm_torchtpu.runner.kv_cache_manager",
        "vllm_torchtpu.runner.tpu_runner",
    ]
    while queue:
        mod_name = queue.pop()
        if mod_name in visited:
            continue
        assert not mod_name.startswith("vllm_torchtpu.models.vllm.deepseek_v41"), (
            f"Runner import graph must stay isolated from deepseek_v41: {mod_name}"
        )
        visited.add(mod_name)
        if not mod_name.startswith(
            ("vllm_torchtpu.runner.", "vllm_torchtpu.platforms.", "vllm_torchtpu.utils")
        ):
            continue
        mod_rel = Path(*mod_name.split("."))
        mod_file = src_root / mod_rel.with_suffix(".py")
        if not mod_file.exists():
            mod_file = src_root / mod_rel / "__init__.py"
        if not mod_file.exists():
            continue
        pkg_parts = (
            mod_name.split(".")
            if mod_file.name == "__init__.py"
            else mod_name.split(".")[:-1]
        )
        mod_tree = ast.parse(mod_file.read_text(encoding="utf-8"))
        for node in ast.walk(mod_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("vllm_torchtpu."):
                        queue.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = pkg_parts[: len(pkg_parts) - node.level + 1]
                    target = ".".join(
                        [*base, *(node.module.split(".") if node.module else [])]
                    )
                else:
                    target = node.module or ""
                if target.startswith("vllm_torchtpu."):
                    queue.append(target)
                    for alias in node.names:
                        if alias.name != "*":
                            queue.append(f"{target}.{alias.name}")
    assert len(visited) >= 3


def test_should_compute_hc_collapse_and_invoke_mhc_post_across_stream_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden_2 = torch.tensor(
        [
            [[1.0, -2.0, 3.0, 0.5], [4.0, 1.0, -1.0, 2.0]],
            [[-1.0, 2.0, 0.0, 3.0], [2.0, -3.0, 1.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    pre_2 = torch.tensor([[0.25, 0.75], [0.8, 0.2]], dtype=torch.float32)
    ref_2 = (hidden_2 * pre_2.unsqueeze(-1)).sum(dim=1)
    torch.testing.assert_close(collapse(hidden_2, pre_2), ref_2)

    torch.manual_seed(17)
    hidden_4 = torch.randn((3, 4, 8), dtype=torch.bfloat16)
    pre_4 = torch.softmax(torch.randn((3, 4), dtype=torch.float32), dim=-1)
    ref_4 = (hidden_4.float() * pre_4.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    torch.testing.assert_close(collapse(hidden_4, pre_4), ref_4, atol=1e-2, rtol=1e-2)

    with set_vllm_model_wrapper_context(mesh=cast(Any, None)):
        xm = torch.empty((3, 4), dtype=torch.bfloat16, device="meta")
        hm = torch.empty((3, 2, 4), dtype=torch.bfloat16, device="meta")
        pm_m = torch.empty((3, 2, 1), dtype=torch.float32, device="meta")
        cm_m = torch.empty((3, 2, 2), dtype=torch.float32, device="meta")
        out_m = mhc_post(xm, hm, pm_m, cm_m)
        assert out_m.shape == (3, 2, 4)
        assert out_m.device.type == "meta"

    monkeypatch.setattr(model_mod, "get_mhc_post_op", lambda: mhc_post_torch)
    out_cpu = mhc_post(
        torch.full((3, 4), 1.5, dtype=torch.float32),
        torch.ones((3, 2, 4), dtype=torch.float32),
        torch.ones((3, 2, 1), dtype=torch.float32),
        torch.eye(2, dtype=torch.float32).unsqueeze(0).expand(3, 2, 2).contiguous(),
    )
    assert out_cpu.shape == (3, 2, 4)
    assert torch.isfinite(out_cpu).all()


def test_should_execute_decoder_layer_branches_and_stage_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_submodules(monkeypatch)
    vcfg = _make_stub_vllm_config()
    layout = cast(Any, SimpleNamespace(layer_ids=(0,)))
    layer_0 = DeepseekV41DecoderLayer(
        vcfg, prefix="model.layers.0", engram_layout=layout
    )
    layer_1 = DeepseekV41DecoderLayer(
        vcfg, prefix="model.layers.1", engram_layout=layout
    )
    _zero_hc_params(nn.ModuleList([layer_0, layer_1]))
    layer_0.hc_attn_fn_broadcast = torch.zeros((8, 16), dtype=torch.float32)

    positions = torch.arange(3, dtype=torch.int32)
    input_ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    hidden_2d = torch.ones((3, 16), dtype=torch.float32)
    h_out, res, post_mix, res_mix, ffn_pre, aux_none = layer_0(
        hidden_2d, positions, input_ids
    )
    assert h_out.shape == (3, 16)
    assert res.shape == (3, 2, 16)
    torch.testing.assert_close(
        post_mix, torch.ones_like(post_mix), atol=1e-4, rtol=1e-4
    )
    assert aux_none is None

    hidden_3d = torch.ones((3, 2, 16), dtype=torch.float32)
    h_out3, res3, post3, res_m3, ffn_pre3, _ = layer_1(
        hidden_3d, positions, input_ids, pre_mix=ffn_pre
    )
    assert h_out3.shape == (3, 16)

    engram_hashes = torch.zeros((3, 1, 2), dtype=torch.int64)
    engram_mask = torch.ones(3, dtype=torch.bool)
    _, _, _, _, _, aux_engram = layer_0(
        h_out,
        positions,
        input_ids,
        ffn_pre,
        post_mix,
        res_mix,
        res,
        engram_hashes,
        engram_mask,
        capture_previous_aux=True,
    )
    assert aux_engram is not None and aux_engram.shape == (3, 16)

    _, _, _, _, _, aux_no_engram = layer_1(
        h_out3,
        positions,
        input_ids,
        ffn_pre3,
        post3,
        res_m3,
        res3,
        capture_previous_aux=False,
    )
    assert aux_no_engram is None

    owner = cast(Any, nn.Module())
    stage_full = DeepseekV41EncoderStage(
        owner=owner, stage_prefix="p.full", stage=CedStage.FULL
    )
    assert stage_full.prefix == "p.full"
    stage_dec = DeepseekV41DecoderStage(
        owner=owner,
        stage_prefix="p.dec",
        stage=CedStage.DECODER,
        compile_tag="v41_decoder",
    )
    assert stage_dec.prefix == "v41_decoder"
    with pytest.raises(ValueError, match="not a valid CedStage"):
        DeepseekV41EncoderStage(
            owner=owner, stage_prefix="p.bad", stage=cast(CedStage, "invalid_stage")
        )

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        layer_bf16 = DeepseekV41DecoderLayer(vcfg, prefix="model.layers.0")
    finally:
        torch.set_default_dtype(prev_dtype)
    assert layer_bf16.hc_attn_fn.dtype == torch.float32
    assert layer_bf16.hc_ffn_fn.dtype == torch.float32
    assert layer_bf16.hc_attn_base.dtype == torch.float32
    assert layer_bf16.hc_ffn_base.dtype == torch.float32
    assert layer_bf16.hc_attn_scale.dtype == torch.float32
    assert layer_bf16.hc_ffn_scale.dtype == torch.float32
    _zero_hc_params(nn.ModuleList([layer_bf16]))
    layer_bf16.hc_attn_fn_broadcast = torch.zeros((8, 16), dtype=torch.bfloat16)
    layer_bf16.hc_attn_scale = nn.Parameter(
        torch.zeros(3, dtype=torch.bfloat16), requires_grad=False
    )
    layer_bf16.hc_attn_base = nn.Parameter(
        torch.zeros(8, dtype=torch.bfloat16), requires_grad=False
    )
    out_bf16, _, _, _, pre_bf16, _ = layer_bf16(
        torch.ones((3, 16), dtype=torch.bfloat16), positions, input_ids
    )
    assert out_bf16.shape == (3, 16)
    assert pre_bf16.dtype == torch.float32

    counter = CompileCounter()
    compiled_layer = torch.compile(
        lambda x, pos, ids: layer_0(x, pos, ids),
        backend=counter,
        fullgraph=False,
    )
    compiled_layer(hidden_2d, positions, input_ids)
    frames_after_first = counter.frame_count
    compiled_layer(hidden_2d * 0.5, positions, input_ids)
    assert counter.frame_count == frames_after_first


def test_should_resolve_ced_config_and_run_full_stage_with_replay_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_submodules(monkeypatch)
    warnings: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        model_mod.logger, "warning_once", lambda *args: warnings.append(args)
    )
    vcfg_disabled = _make_stub_vllm_config(
        enable_prefix_caching=True,
        swa_bounded_replay=False,
        cand_src=-1,
        with_engram=False,
    )
    model_full = DeepseekV41Model(vllm_config=vcfg_disabled, prefix="model")
    assert hasattr(model_full, "full_stage")
    assert not hasattr(model_full, "encoder_stage")
    assert callable(model_full.mhc_post_op)
    # Prefix caching without bounded replay disables two-stage CED silently.
    assert warnings == []

    vcfg_kv = _make_stub_vllm_config(
        enable_prefix_caching=True,
        swa_bounded_replay=True,
        num_hidden_layers=5,
        kv_source_layer_ids=[1, 3],
        with_engram=False,
    )
    model_kv = DeepseekV41Model(vllm_config=vcfg_kv, prefix="model")
    assert hasattr(model_kv, "encoder_stage") and hasattr(model_kv, "decoder_stage")
    kv_layers = [cast(Any, layer) for layer in model_kv.layers]
    assert kv_layers[3].attn.ced_global_from_encoder is True
    assert [layer.attn.ced_decoder for layer in kv_layers] == [
        False,
        False,
        False,
        True,
        True,
    ]

    vcfg_oob = _make_stub_vllm_config(
        enable_prefix_caching=True,
        swa_bounded_replay=True,
        num_hidden_layers=5,
        kv_source_layer_ids=[5],
        with_engram=False,
    )
    model_oob = DeepseekV41Model(vllm_config=vcfg_oob, prefix="model")
    assert hasattr(model_oob, "full_stage")

    _zero_hc_params(model_full.layers)
    model_full.finalize_mhc_broadcast_weights()
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    monkeypatch.setattr(
        model_mod.upstream, "is_forward_context_available", lambda: False
    )
    out_full = model_full(ids, pos)
    assert isinstance(out_full, torch.Tensor) and out_full.shape == (4, 16)

    model_full.aux_hidden_state_layers = (1, 2)
    out_aux, aux_list = cast(
        tuple[torch.Tensor, list[torch.Tensor]],
        model_full(ids, pos, inputs_embeds=torch.ones((4, 16), dtype=torch.float32)),
    )
    assert out_aux.shape == (4, 16) and len(aux_list) == 2

    seen_replay: list[torch.Tensor] = []
    orig_full = model_full.full_stage.forward

    def _spy_full(*args: Any, **kwargs: Any) -> Any:
        ctx_now = model_mod.upstream.get_forward_context()
        seen_replay.append(
            ctx_now.additional_kwargs["deepseek_v41_replay_starts"].clone()
        )
        return orig_full(*args, **kwargs)

    monkeypatch.setattr(model_full.full_stage, "forward", _spy_full)
    full_meta = SimpleNamespace(
        seq_lens=torch.tensor([4], dtype=torch.int32),
        replay_starts_cpu=(2,),
    )
    with _override_ctx(monkeypatch, {"l0": full_meta}):
        out_ctx, _ = cast(tuple[torch.Tensor, list[torch.Tensor]], model_full(ids, pos))
    assert out_ctx.shape == (4, 16)
    assert torch.equal(seen_replay[-1], torch.tensor([2], dtype=torch.int32))
    with pytest.raises(ValueError, match="not a valid CedStage"):
        model_full.forward_stage(ids, pos, stage=cast(CedStage, "invalid_stage"))


def test_should_run_ced_replay_engram_staging_and_dp_uniform_lockstep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_submodules(monkeypatch)
    vcfg_ced = _make_stub_vllm_config(dp_size=2, enable_ep=True, num_hidden_layers=4)
    model_ced = DeepseekV41Model(vllm_config=vcfg_ced, prefix="model")
    ced_layers = [cast(Any, layer) for layer in model_ced.layers]
    assert ced_layers[2].attn.ced_global_from_encoder is True
    assert [layer.attn.ced_decoder for layer in ced_layers] == [
        False,
        False,
        True,
        True,
    ]
    assert model_ced.engram_dp_shared_memory is True
    _zero_hc_params(model_ced.layers)
    model_ced.finalize_mhc_broadcast_weights()
    monkeypatch.setattr(
        model_mod, "get_dp_group", lambda: SimpleNamespace(cpu_group=None)
    )

    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    raw = torch.zeros((8, 128), dtype=torch.int32)
    ced_layers[0].attn.swa_cache_layer.bind_kv_cache(
        torch.zeros((1, 4, 256), dtype=torch.bfloat16).expand(2, -1, -1),
        raw_cache=raw,
        layout=((2, 4, 256), torch.bfloat16, 2048, 0),
    )
    swa_meta = SimpleNamespace(
        seq_lens=torch.tensor([4], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        block_tables=torch.tensor([[0, 1]], dtype=torch.int32),
        slot_mapping=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        query_start_loc_cpu=None,
        seq_lens_cpu=None,
        prompt_lens_cpu=None,
        replay_starts_cpu=None,
    )

    # Full-stage with no forward context hits dummy_hashes without ctx.
    vcfg_no_ctx = _make_stub_vllm_config(
        enable_prefix_caching=True, swa_bounded_replay=False, with_engram=True
    )
    model_no_ctx = DeepseekV41Model(vllm_config=vcfg_no_ctx, prefix="model")
    _zero_hc_params(model_no_ctx.layers)
    model_no_ctx.finalize_mhc_broadcast_weights()
    monkeypatch.setattr(
        model_mod.upstream, "is_forward_context_available", lambda: False
    )
    assert cast(torch.Tensor, model_no_ctx(ids, pos)).shape == (4, 16)
    assert cast(
        torch.Tensor,
        model_no_ctx(None, pos, inputs_embeds=torch.ones((4, 16))),
    ).shape == (4, 16)

    # Non-dict attn_metadata and unbound Engram cache hit dummy_hashes under CED.
    with _override_ctx(monkeypatch, "not_a_dict"):
        assert cast(torch.Tensor, model_ced(ids, pos)).shape == (4, 16)

    engram_hash = cast(Any, model_ced.engram_hash)
    assert engram_hash is not None
    engram_hash.cache_ok = False
    with _override_ctx(monkeypatch, {model_ced.engram_swa_prefix: swa_meta}):
        assert cast(torch.Tensor, model_ced(ids, pos)).shape == (4, 16)
    engram_hash.cache_ok = True

    # Verify engram_dp_shared_memory=False path with and without dp_metadata.
    monkeypatch.setattr(
        model_mod.upstream, "can_share_engram_tables", lambda layout: False
    )
    vcfg_noshm = _make_stub_vllm_config(dp_size=2, enable_ep=True)
    model_noshm = DeepseekV41Model(vllm_config=vcfg_noshm, prefix="model")
    _zero_hc_params(model_noshm.layers)
    model_noshm.finalize_mhc_broadcast_weights()
    assert model_noshm.engram_dp_shared_memory is False
    with _override_ctx(monkeypatch, "not_a_dict") as ctx_ns:
        assert cast(torch.Tensor, model_noshm(ids, pos)).shape == (4, 16)
        ctx_ns.dp_metadata = SimpleNamespace()
        assert cast(torch.Tensor, model_noshm(ids, pos)).shape == (4, 16)

    # Verify lookback_token_ids None vs Tensor + DP-uniform num_tokens lockstep.
    sync_calls: list[tuple[int, Any]] = []
    orig_sync = model_mod.ced_mod.sync_decoder_replay_plan

    def _spy_sync(
        plan: Any,
        meta: Any,
        num_tokens: int,
        cpu_group: Any,
        **kwargs: Any,
    ) -> Any:
        sync_calls.append((num_tokens, plan))
        return orig_sync(plan, meta, num_tokens, cpu_group, **kwargs)

    monkeypatch.setattr(model_mod.ced_mod, "sync_decoder_replay_plan", _spy_sync)

    with _override_ctx(monkeypatch, {model_ced.engram_swa_prefix: swa_meta}):
        assert cast(torch.Tensor, model_ced(ids, pos)).shape == (4, 16)
        assert (engram_hash.seen_lookbacks[-1] == -1).all()
        custom_lb = torch.tensor([[11, 22]], dtype=torch.int32)
        assert cast(
            torch.Tensor, model_ced(ids, pos, lookback_token_ids=custom_lb)
        ).shape == (4, 16)
        assert torch.equal(engram_hash.seen_lookbacks[-1], custom_lb)

        # Lock DP-uniform num_tokens passed to sync_decoder_replay_plan across ranks.
        sync_calls.clear()
        dp_ids = torch.zeros(8, dtype=torch.int32)
        dp_pos = torch.arange(8, dtype=torch.int32)
        swa_meta.query_start_loc_cpu = (0, 3)
        swa_meta.seq_lens_cpu = (5,)
        swa_meta.prompt_lens_cpu = (5,)
        swa_meta.replay_starts_cpu = (0,)
        model_ced(dp_ids, dp_pos)
        swa_meta.query_start_loc_cpu = (0, 0)
        swa_meta.seq_lens_cpu = (0,)
        swa_meta.prompt_lens_cpu = (0,)
        swa_meta.replay_starts_cpu = (0,)
        model_ced(dp_ids, dp_pos)
        assert [tok for tok, _ in sync_calls] == [8, 8]
        swa_meta.query_start_loc_cpu = None
        swa_meta.seq_lens_cpu = None
        swa_meta.prompt_lens_cpu = None
        swa_meta.replay_starts_cpu = None

        seen_enc_replay: list[torch.Tensor] = []
        seen_dec_win: list[torch.Tensor] = []
        seen_dec_replay: list[torch.Tensor] = []
        seen_dec_cand: list[torch.Tensor] = []
        seen_dec_pad_dp: list[
            tuple[list[bool] | None, list[int] | None, int | None]
        ] = []
        orig_enc = model_ced.encoder_stage.forward
        orig_dec = model_ced.decoder_stage.forward

        def _spy_enc(*args: Any, **kwargs: Any) -> Any:
            ctx_now = model_mod.upstream.get_forward_context()
            seen_enc_replay.append(
                ctx_now.additional_kwargs["deepseek_v41_replay_starts"].clone()
            )
            return orig_enc(*args, **kwargs)

        def _spy_dec(*args: Any, **kwargs: Any) -> Any:
            ctx_now = model_mod.upstream.get_forward_context()
            seen_dec_win.append(
                ctx_now.additional_kwargs["deepseek_v41_window_starts"].clone()
            )
            seen_dec_replay.append(
                ctx_now.additional_kwargs["deepseek_v41_replay_starts"].clone()
            )
            if model_ced.candidate_block_buffer is not None:
                seen_dec_cand.append(model_ced.candidate_block_buffer[:4].clone())
            dummy_ids = torch.zeros((args[1].shape[0], 1), dtype=torch.int32)
            dummy_w = torch.ones((args[1].shape[0], 1), dtype=torch.float32)
            _, masked_w = token_padding.zero_routing_weights_for_padding(
                dummy_ids, dummy_w, is_local_tensor=True
            )
            pad_now = (masked_w[:, 0] == 0.0).tolist()
            dp_now = (
                None
                if ctx_now.dp_metadata is None
                else ctx_now.dp_metadata.num_tokens_across_dp_cpu.tolist()
            )
            bd_now = (
                None
                if ctx_now.batch_descriptor is None
                else ctx_now.batch_descriptor.num_tokens
            )
            seen_dec_pad_dp.append((pad_now, dp_now, bd_now))
            return orig_dec(*args, **kwargs)

        monkeypatch.setattr(model_ced.encoder_stage, "forward", _spy_enc)
        monkeypatch.setattr(model_ced.decoder_stage, "forward", _spy_dec)

        # Identity plan with zero and non-zero replay_starts.
        monkeypatch.setattr(
            model_mod.ced_mod,
            "plan_decoder_replay",
            lambda *a: DecoderReplayPlan((0, 1, 2, 3), (0, 4), (0,), 4, True),
        )
        assert cast(torch.Tensor, model_ced(ids, pos)).shape == (4, 16)
        assert torch.equal(seen_dec_replay[-1], torch.tensor([0], dtype=torch.int32))

        monkeypatch.setattr(
            model_mod.ced_mod,
            "plan_decoder_replay",
            lambda *a: DecoderReplayPlan((0, 1, 2, 3), (0, 4), (2,), 4, True),
        )
        assert cast(torch.Tensor, model_ced(ids, pos)).shape == (4, 16)
        assert torch.equal(seen_dec_replay[-1], torch.tensor([2], dtype=torch.int32))

        # Zero-token fast path with and without aux_hidden_state_layers.
        monkeypatch.setattr(
            model_mod.ced_mod,
            "plan_decoder_replay",
            lambda *a: DecoderReplayPlan((), (0, 0), (0,), 0),
        )
        z_plain = cast(torch.Tensor, model_ced(ids, pos))
        assert z_plain.shape == (4, 16) and (z_plain == 0).all()
        model_ced.aux_hidden_state_layers = (1,)
        z_out, z_aux = cast(
            tuple[torch.Tensor, list[torch.Tensor]], model_ced(ids, pos)
        )
        assert z_out.shape == (4, 16) and len(z_aux) == 1

        # Narrowed replay with encoder/decoder/end aux layers.
        monkeypatch.setattr(
            model_mod.ced_mod,
            "plan_decoder_replay",
            lambda *a: DecoderReplayPlan((1, 3), (0, 2), (2,), 4),
        )
        model_ced.aux_hidden_state_layers = (1, 2, 4)
        rep_out, rep_aux = cast(
            tuple[torch.Tensor, list[torch.Tensor]], model_ced(ids, pos)
        )
        assert rep_out.shape == (4, 16) and len(rep_aux) == 3

        # Narrowed replay with input_ids=None and candidate source in decoder.
        vcfg_ced_single = _make_stub_vllm_config(
            dp_size=1, enable_ep=False, num_hidden_layers=4, cand_src=3
        )
        model_single = DeepseekV41Model(vllm_config=vcfg_ced_single, prefix="model")
        _zero_hc_params(model_single.layers)
        model_single.finalize_mhc_broadcast_weights()
        model_single.aux_hidden_state_layers = (1, 2, 4)
        rep_no_ids, _ = cast(
            tuple[torch.Tensor, list[torch.Tensor]],
            model_single(None, pos, inputs_embeds=torch.ones((4, 16))),
        )
        assert rep_no_ids.shape == (4, 16)

        # Narrowed replay with candidate_block_buffer gather, token_padding restore,
        # dp_metadata and batch_descriptor updates.
        swa_meta.replay_starts_cpu = (4,)
        model_ced.config.candidate_source_layer_id = 1
        assert model_ced.candidate_block_buffer is not None
        model_ced.candidate_block_buffer[:4] = torch.tensor(
            [[10, 11], [20, 21], [30, 31], [40, 41]], dtype=torch.int32
        )
        monkeypatch.setattr(
            model_mod.ced_mod,
            "plan_decoder_replay",
            lambda *a: DecoderReplayPlan((1, 3), (0, 2), (8,), 3),
        )
        pad_state = token_padding.TokenPaddingState.create(8, "cpu")
        token_padding.set_padding_state(pad_state)
        try:
            token_padding.mark_padding(3, 4)
            ctx_cur = model_mod.upstream.get_forward_context()
            ctx_cur.dp_metadata = model_mod.DPMetadata(
                torch.tensor([4, 4], dtype=torch.int32)
            )
            ctx_cur.batch_descriptor = fc_mod.BatchDescriptor(num_tokens=4)
            narrow_out, _ = cast(
                tuple[torch.Tensor, list[torch.Tensor]], model_ced(ids, pos)
            )
            assert narrow_out.shape == (4, 16)
            assert torch.equal(
                seen_enc_replay[-1], torch.tensor([4], dtype=torch.int32)
            )
            assert torch.equal(seen_dec_win[-1], torch.tensor([4], dtype=torch.int32))
            assert torch.equal(
                seen_dec_replay[-1], torch.tensor([8], dtype=torch.int32)
            )
            assert seen_dec_cand[-1][:3].tolist() == [[20, 21], [40, 41], [40, 41]]
            assert seen_dec_pad_dp[-1] == ([False, False, True], [3, 3], 3)
            assert pad_state.get_local_padding_mask(4).tolist() == [
                False,
                False,
                False,
                True,
            ]
        finally:
            token_padding.set_padding_state(None)

        # Verify synchronize_tensors(wait=True) for staged Engram + eager DP>1 embed.
        synced: list[tuple[int, bool]] = []
        monkeypatch.setattr(
            model_mod,
            "synchronize_tensors",
            lambda ts, wait=True: synced.append((len(ts), wait)),
        )
        eng0 = cast(_StubEngram, ced_layers[0].engram)
        eng0.staged_raw = torch.ones((8,), dtype=torch.int32)
        eng0.active_staged = torch.ones((8,), dtype=torch.int32)
        eng0.active_raw = torch.ones((4, 2), dtype=torch.int32)
        tpu_ids = SimpleNamespace(
            shape=(4,),
            device=SimpleNamespace(type="tpu"),
            new_full=lambda sh, val: torch.full(sh, val, dtype=torch.int32),
        )
        tpu_pos = SimpleNamespace(shape=(4,), device=SimpleNamespace(type="tpu"))
        monkeypatch.setattr(
            model_mod.upstream,
            "image_sentinel_mask",
            lambda tensor: torch.zeros(tensor.shape, dtype=torch.bool),
        )
        seen_enc_embeds: list[Any] = []
        monkeypatch.setattr(
            model_ced,
            "embed_input_ids",
            lambda _ids: torch.full((4, 16), 3.0, dtype=torch.float32),
        )
        monkeypatch.setattr(
            model_ced.encoder_stage,
            "forward",
            lambda *args, **kwargs: (
                seen_enc_embeds.append(args[3]),
                orig_enc(ids, pos, args[2], args[3], None, None),
            )[1],
        )
        monkeypatch.setattr(
            model_mod.ced_mod,
            "plan_decoder_replay",
            lambda *a: DecoderReplayPlan((), (0, 0), (0,), 0),
        )
        orig_as_tensor = torch.as_tensor
        monkeypatch.setattr(
            torch,
            "as_tensor",
            lambda data, dtype=None, device=None: orig_as_tensor(
                data,
                dtype=dtype,
                device="cpu" if getattr(device, "type", None) == "tpu" else device,
            ),
        )
        orig_zeros = torch.zeros
        monkeypatch.setattr(
            torch,
            "zeros",
            lambda *args, **kwargs: orig_zeros(
                *args,
                **{
                    **kwargs,
                    "device": (
                        "cpu"
                        if getattr(kwargs.get("device"), "type", None) == "tpu"
                        else kwargs.get("device")
                    ),
                },
            ),
        )
        orig_arange = torch.arange
        monkeypatch.setattr(
            torch,
            "arange",
            lambda *args, **kwargs: orig_arange(
                *args,
                **{
                    **kwargs,
                    "device": (
                        "cpu"
                        if getattr(kwargs.get("device"), "type", None) == "tpu"
                        else kwargs.get("device")
                    ),
                },
            ),
        )
        monkeypatch.setattr(
            model_mod,
            "cache_slots",
            lambda _swa, _meta, _pos: torch.arange(4, dtype=torch.int32),
        )
        model_ced(cast(Any, tpu_ids), cast(Any, tpu_pos))
        assert seen_enc_embeds[-1] is not None and (seen_enc_embeds[-1] == 3.0).all()
        assert synced == [(1, False), (2, True)]


def test_should_validate_causal_lm_config_and_capture_delayed_mhc_aux_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_submodules(monkeypatch)
    with pytest.raises(NotImplementedError, match="PP=1"):
        DeepseekV41ForCausalLM(vllm_config=_make_stub_vllm_config(pp_size=2))
    with pytest.raises(NotImplementedError, match="DP with EP"):
        DeepseekV41ForCausalLM(
            vllm_config=_make_stub_vllm_config(dp_size=2, enable_ep=False)
        )
    with pytest.raises(NotImplementedError, match="Unsupported spec"):
        DeepseekV41ForCausalLM(vllm_config=_make_stub_vllm_config(spec_method="mtp"))

    vcfg_ep = _make_stub_vllm_config(
        dp_size=2, enable_ep=True, spec_method="ngram", enable_prefix_caching=True
    )
    vcfg_ep.model_config.hf_config.n_shared_experts = 1
    lm_ep = DeepseekV41ForCausalLM(vllm_config=vcfg_ep)
    assert lm_ep.num_local_physical_experts == 4
    with pytest.raises(NotImplementedError, match="Specialized decode"):
        lm_ep.model(
            torch.tensor([1, 2], dtype=torch.int32),
            torch.arange(2, dtype=torch.int32),
            decode_step=object(),
        )
    assert lm_ep.num_shared_experts == 1

    vcfg = _make_stub_vllm_config(spec_method="dspark", enable_prefix_caching=True)
    vcfg.model_config.hf_config.expert_dtype = "fp4"
    vcfg.model_config.hf_config.weight_block_size = [32, 32]
    lm = DeepseekV41ForCausalLM(vllm_config=vcfg)
    assert isinstance(cast(object, lm), RpaSmemPageTableModel)
    assert isinstance(cast(object, lm), TokenLookbackModel)
    assert lm.uses_rpa_smem_page_table is False
    assert lm.token_lookback_depth == 2
    assert lm.num_moe_layers == 2
    _zero_hc_params(lm.model.layers)
    lm.process_weights_after_loading()
    assert lm.hf_to_vllm_mapper.apply(
        [
            ("layers.0.ffn.gate.bias_vl", torch.zeros(1)),
            ("layers.0.attn.wo_a.scale", torch.zeros(1)),
            ("layers.0.attn.wo_b.weight", torch.zeros(1)),
        ]
    )
    mapped = dict(
        lm.hf_to_vllm_mapper.apply(
            [
                ("layers.0.ffn.gate.bias_vl", torch.zeros(1)),
                ("layers.0.attn.wo_a.scale", torch.ones(1)),
                ("layers.0.attn.wo_b.weight", torch.ones(1)),
            ]
        )
    )
    assert "model.layers.0.ffn.gate.bias_vl" not in mapped
    assert "model.layers.0.attn.wo_a.weight_scale_inv" in mapped
    assert "model.layers.0.attn.wo_b.weight" in mapped

    lm.set_aux_hidden_state_layers((2, 3))
    assert lm.model.aux_hidden_state_layers == (1, 2)
    lm.set_aux_hidden_state_layers((1, 2))
    assert lm.model.aux_hidden_state_layers == (1, 2)

    vcfg_plain = _make_stub_vllm_config(enable_prefix_caching=True, with_engram=False)
    lm_plain = DeepseekV41ForCausalLM(vllm_config=vcfg_plain)
    assert lm_plain.token_lookback_depth == 0
    _zero_hc_params(lm_plain.model.layers)
    lm_plain.process_weights_after_loading()
    lm_plain.set_aux_hidden_state_layers((1, 2))
    assert lm_plain.model.aux_hidden_state_layers == (1, 2)

    monkeypatch.setattr(
        model_mod.upstream, "is_forward_context_available", lambda: False
    )
    ids = torch.tensor([1, 2], dtype=torch.int32)
    pos = torch.tensor([0, 1], dtype=torch.int32)
    out, aux = cast(tuple[torch.Tensor, list[torch.Tensor]], lm(ids, pos))
    assert out.shape == (2, 16) and len(aux) == 2
    out_plain, _ = cast(tuple[torch.Tensor, list[torch.Tensor]], lm_plain(ids, pos))
    assert out_plain.shape == (2, 16)

    for ced_on in (False, True):
        vcfg4 = _make_stub_vllm_config(
            spec_method="dspark",
            enable_prefix_caching=True,
            swa_bounded_replay=ced_on,
            with_engram=False,
            num_hidden_layers=4,
            kv_source_layer_ids=[1, 2],
        )
        vcfg4.model_config.hf_config.dspark_target_layer_ids = [1, 2, 3]
        torch.manual_seed(1234)
        lm4 = DeepseekV41ForCausalLM(vllm_config=vcfg4)
        assert hasattr(lm4.model, "encoder_stage") is ced_on
        _zero_hc_params(lm4.model.layers)
        for layer_idx, raw_layer in enumerate(lm4.model.layers):
            layer_i = cast(DeepseekV41DecoderLayer, raw_layer)
            layer_i.hc_attn_base.data.fill_(float(layer_idx + 1) * 0.1)
            layer_i.hc_ffn_base.data.fill_(float(layer_idx + 1) * 0.2)
        lm4.process_weights_after_loading()
        target_ids = (1, 2, 3)
        lm4.set_aux_hidden_state_layers(tuple(idx + 1 for idx in target_ids))
        assert lm4.model.aux_hidden_state_layers == target_ids

        manual_inputs: dict[int, torch.Tensor] = {}
        h_cur = lm4.model.embed_input_ids(ids)
        res_cur: torch.Tensor | None = None
        pm_cur: torch.Tensor | None = None
        rm_cur: torch.Tensor | None = None
        pre_cur: torch.Tensor | None = None
        for layer_idx, raw_layer in enumerate(lm4.model.layers):
            layer_i = cast(DeepseekV41DecoderLayer, raw_layer)
            if res_cur is not None:
                assert pm_cur is not None and rm_cur is not None
                manual_inputs[layer_idx] = (
                    mhc_post(h_cur, res_cur, pm_cur, rm_cur).float().mean(dim=1)
                )
            h_cur, res_cur, pm_cur, rm_cur, pre_cur, _ = layer_i(
                h_cur, pos, ids, pre_cur, pm_cur, rm_cur, res_cur
            )
        assert not torch.equal(manual_inputs[1], manual_inputs[2])
        assert not torch.equal(manual_inputs[2], manual_inputs[3])

        with _override_ctx(monkeypatch, "not_a_dict"):
            out4, aux4 = cast(tuple[torch.Tensor, list[torch.Tensor]], lm4(ids, pos))
        assert out4.shape == (2, 16) and len(aux4) == 3
        for captured, target_idx in zip(aux4, target_ids, strict=True):
            assert torch.equal(captured, manual_inputs[target_idx])


def test_should_construct_remap_load_and_insert_context_kv_for_dspark(
    stub_dsv41_ops: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del stub_dsv41_ops
    _patch_stub_submodules(monkeypatch)
    vcfg_bad = _make_stub_vllm_config(spec_method="dspark", num_spec=8)
    with pytest.raises(ValueError, match="exceeds sliding window"):
        DSparkDeepseekV41Model(vllm_config=vcfg_bad)

    vcfg_bad_spec = _make_stub_vllm_config(spec_method="dspark", num_spec=4)
    vcfg_bad_spec.num_lookahead_tokens = 2
    with pytest.raises(ValueError, match="exceeds sliding window"):
        DSparkDeepseekV41Model(vllm_config=vcfg_bad_spec)

    vcfg = _make_stub_vllm_config(spec_method="dspark", num_spec=2)
    orig_routed = vcfg.model_config.hf_config.n_routed_experts
    orig_topk = vcfg.model_config.hf_config.num_experts_per_tok
    dm = DSparkDeepseekV41ForCausalLM(vllm_config=vcfg)
    assert vcfg.model_config.hf_config.n_routed_experts == orig_routed
    assert vcfg.model_config.hf_config.num_experts_per_tok == orig_topk

    dm.embed_tokens = nn.Embedding(64, 16)
    dm.model.embed_tokens = dm.embed_tokens
    dm.lm_head = nn.Linear(16, 64, bias=False)
    _zero_hc_params(dm.model.layers)

    assert dm.get_draft_attn_causal() == [False, False]
    assert len(dm.get_draft_kv_cache_layer_names()) == 2
    assert (
        dm.map_draft_to_target(torch.tensor([1, 2], dtype=torch.int64)).dtype
        == torch.int32
    )
    assert callable(dm.model.mhc_post_op)

    pos = torch.arange(4, dtype=torch.int32)
    ids = torch.tensor([1, 9, 2, 9], dtype=torch.int32)
    assert dm(ids, pos).shape == (4, 16)
    dm.process_weights_after_loading()
    assert dm(ids, pos).shape == (4, 16)
    assert dm(ids, pos, inputs_embeds=torch.ones((4, 16))).shape == (4, 16)

    dflash_ids = torch.tensor(
        [10, 31, 31, 31, 31, 20, 31, 31, 31, 31, 30, 31, 31, 31, 31, 7],
        dtype=torch.int32,
    )
    out_dflash = dm(dflash_ids, torch.zeros(16, dtype=torch.int32))
    assert out_dflash.shape == (16, 16) and torch.isfinite(out_dflash).all()

    # Empty swa_cache no-op, then bound PagedCacheRows verifying null_block=0 guard.
    aux_cat = torch.ones((4, 32), dtype=torch.float32)
    assert dm.precompute_and_store_context_kv(aux_cat, pos, None).shape == (4, 16)

    raw_swa_0 = torch.zeros((12, ROW_WORDS), dtype=torch.int32)
    raw_swa_1 = torch.zeros((12, ROW_WORDS), dtype=torch.int32)
    for idx_layer, raw_buf in enumerate((raw_swa_0, raw_swa_1)):
        cast(Any, dm.model.layers[idx_layer]).attn.swa_cache_layer.bind_kv_cache(
            torch.zeros((1, 2, 512), dtype=torch.bfloat16).expand(3, -1, -1),
            raw_cache=raw_buf,
            layout=((3, 2, 512), torch.bfloat16, 2048, 0),
        )
    slots_with_null = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    dm.precompute_and_store_context_kv(
        torch.ones((4, 16), dtype=torch.bfloat16),
        pos,
        [slots_with_null, slots_with_null],
    )
    assert (raw_swa_0[:4] == 0).all() and (raw_swa_0[4:8] != 0).any()

    # Verify exact window_offset == 0 inclusion vs -1 exclusion on non-null blocks.
    raw_swa_0.zero_()
    raw_swa_1.zero_()
    meta_nonempty = cast(
        Any,
        SimpleNamespace(
            seq_lens=torch.tensor([5], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
        ),
    )
    meta_empty = cast(
        Any,
        SimpleNamespace(
            seq_lens=torch.zeros((0,), dtype=torch.int32),
            query_start_loc=torch.tensor([0], dtype=torch.int32),
            block_tables=torch.tensor([[1, 2]], dtype=torch.int32),
        ),
    )
    win_pos = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    dm.precompute_and_store_context_kv(
        torch.ones((4, 16), dtype=torch.bfloat16), win_pos, [meta_nonempty, meta_empty]
    )
    assert (raw_swa_0[:4] == 0).all()
    assert (raw_swa_0[4:6] == 0).all()
    assert (raw_swa_0[6:8] != 0).any() and (raw_swa_0[8:12] != 0).any()

    # Verify slot == 0 is written on dense (non-null-block) SWA tensor caches.
    dense_swa = torch.zeros((2, 2, 512), dtype=torch.bfloat16)
    cast(Any, dm.model.layers[0]).attn.swa_cache_layer.bind_kv_cache(dense_swa)
    dm.precompute_and_store_context_kv(
        torch.ones((4, 16), dtype=torch.bfloat16),
        pos,
        [torch.tensor([-1, 0, 1, -1], dtype=torch.int32), None],
    )
    assert (dense_swa[0, 0] != 0).any() and (dense_swa[1] == 0).all()

    # Verify confidence_head is retained when mtp checkpoint includes confidence_head.*.
    dm_with_conf = DSparkDeepseekV41ForCausalLM(vllm_config=vcfg)
    assert dm_with_conf.model.confidence_head is not None
    conf_w = torch.full((1, 20), 0.25)
    loaded_with_conf = dm_with_conf.load_weights(
        [
            ("mtp.0.main_proj.weight", torch.zeros((16, 32))),
            ("mtp.0.confidence_head.weight", conf_w),
        ]
    )
    assert "model.confidence_head.weight" in loaded_with_conf
    assert dm_with_conf.model.confidence_head is not None
    assert torch.equal(
        cast(nn.Linear, dm_with_conf.model.confidence_head).weight, conf_w
    )

    loaded = dm.load_weights(
        [
            ("layers.0.weight", torch.ones((16, 16))),
            ("mtp.1.ffn.gate.bias_vl", torch.ones((4,))),
            ("mtp.0.main_proj.weight", torch.zeros((16, 32))),
            ("mtp.0.norm.weight", torch.ones((16,))),
            ("mtp.0.markov_head.embed.weight", torch.ones((4, 32))),
            ("mtp.0.markov_head.head.weight", torch.ones((32, 4))),
        ]
    )
    assert "model.main_proj.weight" in loaded
    assert "model.markov_head.markov_w1.weight" in loaded
    assert "model.markov_head.markov_w2.weight" in loaded
    assert dm.model.confidence_head is None

    loaded_after_drop = dm.load_weights(
        [("mtp.0.confidence_head.weight", torch.ones((1, 20)))]
    )
    assert len(loaded_after_drop) == 0

    with pytest.raises(KeyError):
        dm.load_weights([("mtp.99.attn.wo_b.weight", torch.ones((1, 1)))])

    # Verify bfloat16 dtype construction preserves outer float32 default dtype.
    vcfg_bf16 = _make_stub_vllm_config(spec_method="dspark", num_spec=2)
    vcfg_bf16.model_config.dtype = torch.bfloat16
    vcfg_bf16.model_config.hf_config.dspark_block_size = 5
    vcfg_bf16.model_config.hf_config.sample_from_anchor = False
    lookahead_fn = VllmConfig.num_lookahead_tokens.fget
    assert lookahead_fn is not None
    vcfg_bf16.num_lookahead_tokens = lookahead_fn(cast(Any, vcfg_bf16))
    assert vcfg_bf16.num_lookahead_tokens == 3
    assert torch.get_default_dtype() == torch.float32
    dm_bf16 = DSparkDeepseekV41ForCausalLM(vllm_config=vcfg_bf16)
    assert torch.get_default_dtype() == torch.float32
    assert dm_bf16.model.query_block_size == 3
    assert cast(Any, dm_bf16.model.layers[0]).attn.dspark_block_size == 3
    assert dm_bf16.model.main_proj.weight.dtype == torch.bfloat16
    assert dm_bf16.model.norm.weight.dtype == torch.bfloat16


def test_should_disable_ced_and_run_engram_when_engram_layer_is_at_or_past_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_submodules(monkeypatch)
    warnings: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        model_mod.logger, "warning_once", lambda *args: warnings.append(args)
    )
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)

    for engram_layer_id in (2, 3):
        warnings.clear()
        vcfg_engram = _make_stub_vllm_config(
            enable_prefix_caching=True,
            swa_bounded_replay=True,
            num_hidden_layers=4,
            kv_source_layer_ids=[1, 2],
            with_engram=True,
        )
        vcfg_engram.model_config.hf_config.engram_layer_ids = [engram_layer_id]
        vcfg_engram.model_config.hf_config.engram_stub_layout = SimpleNamespace(
            layer_ids=(engram_layer_id,)
        )
        vcfg_no_engram = _make_stub_vllm_config(
            enable_prefix_caching=True,
            swa_bounded_replay=True,
            num_hidden_layers=4,
            kv_source_layer_ids=[1, 2],
            with_engram=False,
        )
        torch.manual_seed(77)
        m_engram = DeepseekV41Model(vllm_config=vcfg_engram, prefix="model")
        assert len(warnings) == 1
        torch.manual_seed(77)
        m_no_engram = DeepseekV41Model(vllm_config=vcfg_no_engram, prefix="model")
        assert len(warnings) == 1
        _zero_hc_params(m_engram.layers)
        _zero_hc_params(m_no_engram.layers)
        m_engram.finalize_mhc_broadcast_weights()
        m_no_engram.finalize_mhc_broadcast_weights()

        assert hasattr(m_engram, "full_stage")
        assert not hasattr(m_engram, "encoder_stage")
        dec_engram = cast(Any, m_engram.layers[engram_layer_id]).engram
        assert dec_engram is not None

        with _override_ctx(monkeypatch, {}):
            out_engram = cast(torch.Tensor, m_engram(ids, pos))
            out_no_engram = cast(torch.Tensor, m_no_engram(ids, pos))
        assert len(dec_engram.prepared) == 1
        assert not torch.allclose(out_engram, out_no_engram, atol=1e-4)


def test_should_change_layer_and_model_output_when_engram_is_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_stub_submodules(monkeypatch)
    vcfg = _make_stub_vllm_config(
        enable_prefix_caching=True,
        swa_bounded_replay=True,
        num_hidden_layers=4,
        kv_source_layer_ids=[1, 2],
        with_engram=True,
    )
    vcfg.model_config.hf_config.engram_layer_ids = [1]
    vcfg.model_config.hf_config.engram_stub_layout = SimpleNamespace(layer_ids=(1,))
    layer = DeepseekV41DecoderLayer(
        vcfg, prefix="model.layers.1", engram_layout=SimpleNamespace(layer_ids=(1,))
    )
    _zero_hc_params(nn.ModuleList([layer]))
    positions = torch.arange(3, dtype=torch.int32)
    input_ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    torch.manual_seed(41)
    hidden = torch.randn((3, 16), dtype=torch.float32)
    residual = torch.randn((3, 2, 16), dtype=torch.float32)
    pre_mix = torch.full((3, 2), 0.5, dtype=torch.float32)
    post_mix = torch.ones((3, 2, 1), dtype=torch.float32)
    res_mix = (
        torch.eye(2, dtype=torch.float32).unsqueeze(0).expand(3, 2, 2).contiguous()
    )
    engram_hashes = torch.zeros((3, 1, 2), dtype=torch.int64)
    engram_mask = torch.ones(3, dtype=torch.bool)

    h_with, res_with, _, _, _, _ = layer(
        hidden,
        positions,
        input_ids,
        pre_mix,
        post_mix,
        res_mix,
        residual,
        engram_hashes,
        engram_mask,
    )
    h_without, res_without, _, _, _, _ = layer(
        hidden,
        positions,
        input_ids,
        pre_mix,
        post_mix,
        res_mix,
        residual,
        None,
        None,
    )
    assert float((res_with - res_without).abs().max()) >= 0.4
    assert not torch.allclose(h_with, h_without, atol=1e-4)

    vcfg_plain = _make_stub_vllm_config(
        enable_prefix_caching=True,
        swa_bounded_replay=True,
        num_hidden_layers=4,
        kv_source_layer_ids=[1, 2],
        with_engram=False,
    )
    torch.manual_seed(91)
    model_engram = DeepseekV41Model(vllm_config=vcfg, prefix="model")
    torch.manual_seed(91)
    model_plain = DeepseekV41Model(vllm_config=vcfg_plain, prefix="model")
    _zero_hc_params(model_engram.layers)
    _zero_hc_params(model_plain.layers)
    model_engram.finalize_mhc_broadcast_weights()
    model_plain.finalize_mhc_broadcast_weights()

    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    assert hasattr(model_engram, "encoder_stage")
    with _override_ctx(monkeypatch, {}):
        out_with = cast(torch.Tensor, model_engram(ids, pos))
        out_without = cast(torch.Tensor, model_plain(ids, pos))
    assert not torch.allclose(out_with, out_without, atol=1e-4)


def test_should_override_dspark_expert_counts_without_mutating_target_config(
    cpu_dist_ctx: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del cpu_dist_ctx
    _patch_real_cpu_layers(monkeypatch)
    vcfg = _make_real_dsv41_vllm_config(
        num_hidden_layers=4,
        num_nextn_predict_layers=1,
        compress_ratios=[0, 2, 1, 1, 0],
        kv_source_layer_ids=[1, 2],
        index_source_layer_ids=[1, 2, 3],
        candidate_source_layer_id=1,
        dspark_target_layer_ids=[2, 3],
    )
    target_hf = vcfg.model_config.hf_config
    target_hf.n_routed_experts = 8
    target_hf.num_experts_per_tok = 4
    target_hf.dspark_n_routed_experts = 8
    target_hf.dspark_num_experts_per_tok = 4
    draft_hf = copy(target_hf)
    draft_hf.dspark_n_routed_experts = 2
    draft_hf.dspark_num_experts_per_tok = 1
    assert vcfg.speculative_config is not None
    vcfg.speculative_config.draft_model_config = cast(
        Any, SimpleNamespace(hf_config=draft_hf)
    )

    with set_current_vllm_config(vcfg):
        draft = DSparkDeepseekV41ForCausalLM(vllm_config=vcfg, prefix="draft")

    assert vcfg.model_config.hf_config is target_hf
    assert target_hf.n_routed_experts == 8
    assert target_hf.num_experts_per_tok == 4
    assert draft_hf.n_routed_experts == 8
    assert draft_hf.num_experts_per_tok == 4
    draft_ffn = cast(DeepseekV41DecoderLayer, draft.model.layers[0]).ffn
    assert draft_ffn.gate.weight.shape[0] == 2
    assert draft_ffn.experts.w1.shape[0] == 2
    assert draft_ffn.experts.top_k == 1


def test_should_bind_canonical_40l_plus_3l_dspark_onto_8_root_pools(
    cpu_dist_ctx: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del cpu_dist_ctx
    _patch_real_cpu_layers(monkeypatch)
    vcfg = _make_real_dsv41_vllm_config(
        num_hidden_layers=40,
        num_nextn_predict_layers=3,
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        candidate_source_layer_id=19,
        dspark_target_layer_ids=[37, 38, 39],
        sliding_window=128,
        block_size=16,
        engram_layer_ids=[1, 15],
        max_model_len=256,
        max_num_batched_tokens=64,
    )
    monkeypatch.setattr(
        model_mod.upstream,
        "can_share_engram_tables",
        lambda layout: False,
    )

    with set_current_vllm_config(vcfg):
        lm = DeepseekV41ForCausalLM(vllm_config=vcfg, prefix="model")
        dspark = DSparkDeepseekV41ForCausalLM(vllm_config=vcfg, prefix="draft")

    assert lm.uses_rpa_smem_page_table is False
    assert lm.token_lookback_depth == 2
    assert len(lm.model.layers) == 40
    assert len(dspark.model.layers) == 3

    runner = _RunnerTestHarness(vcfg, torch.device("cpu"))
    mgr = KVCacheManager(runner)
    v4_alloc_spy = MagicMock(
        side_effect=AssertionError("DsV4KVCacheAllocator must not run for DSv4.1")
    )
    monkeypatch.setattr(mgr, "ds_v4", v4_alloc_spy)
    specs = mgr.get_kv_cache_spec()
    # Canonical 40L+3L: 4 MLA + 4 owned Indexer (L24/28/32/36 share L20) + 43 SWA
    # + 3 State.
    assert len(specs) == 54
    l20_attn = cast(DeepseekV41DecoderLayer, lm.model.layers[20]).attn
    assert l20_attn.indexer is not None
    for shared_idx_layer in (24, 28, 32, 36):
        shared_attn = cast(
            DeepseekV41DecoderLayer, lm.model.layers[shared_idx_layer]
        ).attn
        assert shared_attn.indexer is not None
        assert shared_attn.indexer.k_cache is l20_attn.indexer.k_cache
    v4_alloc_spy.assert_not_called()

    groups = kv_cache_utils.get_kv_cache_groups(vcfg, specs)
    assert len(groups) == 10
    kv_cfg = kv_cache_utils.get_kv_cache_config_from_groups(
        vcfg, groups, available_memory=64 * 1024 * 1024
    )
    block_stride = kv_cfg.kv_cache_tensors[0].block_stride
    assert block_stride == 143_360
    with set_vllm_model_wrapper_context(mesh=cast(Any, None)):
        mgr.initialize_kv_cache(kv_cfg)

    v4_alloc_spy.assert_not_called()
    assert len(runner.kv_cache_raw_tensors) == 8
    physical_bpb = sum(int(t.shape[1]) * 512 for t in runner.kv_cache_raw_tensors)
    assert physical_bpb == block_stride
    assert [int(t.shape[1]) for t in runner.kv_cache_raw_tensors] == [
        64,
        64,
        32,
        64,
        16,
        16,
        16,
        8,
    ]
    assert runner.ds_v41_zero_owner is not None
    for raw in runner.kv_cache_raw_tensors:
        assert (raw[0] == 0).all()
        if raw.shape[0] > 1:
            raw[1].fill_(0x5A5A5A5A)
    runner.zero_blocks_public([1])
    for raw in runner.kv_cache_raw_tensors:
        assert (raw[0] == 0).all()
        if raw.shape[0] > 1:
            assert (raw[1] == 0).all()

    # Synthetic 10-pool 58-spec configuration (4 extra 1x IndexerCache pools).
    l20_idx_spec = specs[l20_attn.indexer.k_cache.prefix]
    assert isinstance(l20_idx_spec, MLAAttentionSpec)
    specs_10p = dict(specs)
    for extra_layer in (24, 28, 32, 36):
        specs_10p[f"model.layers.{extra_layer}.attn.indexer.k_cache"] = l20_idx_spec
    assert len(specs_10p) == 58
    groups_10p = kv_cache_utils.get_kv_cache_groups(vcfg, specs_10p)
    kv_cfg_10p = kv_cache_utils.get_kv_cache_config_from_groups(
        vcfg, groups_10p, available_memory=64 * 1024 * 1024
    )
    assert kv_cfg_10p.kv_cache_tensors[0].block_stride == 208_896


def test_should_load_target_weights_and_expert_mapping_for_vllm_033_seam(
    cpu_dist_ctx: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del cpu_dist_ctx
    _patch_real_cpu_layers(monkeypatch)
    vcfg = _make_real_dsv41_vllm_config(
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        compress_ratios=[0, 2, 0],
        kv_source_layer_ids=[1],
        index_source_layer_ids=[1],
        candidate_source_layer_id=1,
        dspark_target_layer_ids=[0, 1],
        sliding_window=32,
        block_size=16,
        hidden_size=128,
        num_attention_heads=16,
        o_groups=2,
        o_lora_rank=128,
        engram_layer_ids=[],
        max_model_len=64,
        max_num_batched_tokens=16,
    )
    with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
        lm = DeepseekV41ForCausalLM(vllm_config=vcfg, prefix="model")

    first_layer = cast(DeepseekV41DecoderLayer, lm.model.layers[0])
    assert first_layer.ffn.use_native_mega_moe is False
    assert first_layer.ffn.n_redundant_experts == 0
    mapping = lm.get_expert_mapping()
    assert len(mapping) > 0
    assert first_layer.hc_attn_fn_broadcast is None

    wq_a_shape = (
        vcfg.model_config.hf_config.q_lora_rank,
        vcfg.model_config.hf_config.hidden_size,
    )
    wkv_shape = (
        vcfg.model_config.hf_config.head_dim,
        vcfg.model_config.hf_config.hidden_size,
    )
    loaded = lm.load_weights(
        [
            ("embed.weight", torch.zeros_like(lm.model.embed_tokens.weight)),
            ("norm.weight", torch.ones_like(lm.model.norm.weight)),
            ("head.weight", torch.zeros_like(cast(nn.Linear, lm.lm_head).weight)),
            ("layers.0.ffn.gate.bias_vl", torch.ones((4,))),
            ("layers.0.attn.wq_a.weight", torch.ones(wq_a_shape, dtype=torch.bfloat16)),
            ("layers.0.attn.wkv.weight", torch.ones(wkv_shape, dtype=torch.bfloat16)),
            (
                "layers.1.attn.compressor.wkv.weight",
                torch.ones(wkv_shape, dtype=torch.bfloat16),
            ),
            (
                "layers.1.attn.compressor.wgate.weight",
                torch.ones(wkv_shape, dtype=torch.bfloat16),
            ),
            ("mtp.0.norm.weight", torch.ones((128,), dtype=torch.bfloat16)),
        ]
    )
    assert "model.embed_tokens.weight" in loaded
    assert "lm_head.weight" in loaded
    assert "model.layers.0.attn.fused_wqa_wkv.weight" in loaded
    assert "model.layers.1.attn.compressor.fused_wkv_wgate.weight" in loaded
    assert all("bias_vl" not in name and "mtp." not in name for name in loaded)
    assert first_layer.hc_attn_fn_broadcast is not None


def test_should_match_ced_replay_dspark_verify_rollback_and_keep_null_block_zero_cpu(
    cpu_dist_ctx: None,
    stub_dsv41_ops: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del cpu_dist_ctx, stub_dsv41_ops
    _patch_real_cpu_layers(monkeypatch)
    vcfg = _make_real_dsv41_vllm_config(
        num_hidden_layers=4,
        num_nextn_predict_layers=1,
        compress_ratios=[0, 2, 1, 1, 0],
        kv_source_layer_ids=[1, 2],
        index_source_layer_ids=[1, 2, 3],
        candidate_source_layer_id=1,
        dspark_target_layer_ids=[2, 3],
        sliding_window=32,
        block_size=16,
        hidden_size=128,
        num_attention_heads=16,
        o_groups=2,
        o_lora_rank=128,
        engram_layer_ids=[],
        max_model_len=256,
        max_num_batched_tokens=64,
        num_speculative_tokens=5,
    )

    with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
        torch.manual_seed(2026)
        lm = DeepseekV41ForCausalLM(vllm_config=vcfg, prefix="model")
        lm.set_aux_hidden_state_layers((3, 4))
        torch.manual_seed(2027)
        dspark = DSparkDeepseekV41ForCausalLM(vllm_config=vcfg, prefix="draft")
        dspark.embed_tokens = lm.model.embed_tokens
        dspark.model.embed_tokens = lm.model.embed_tokens

    _seed_model_params(lm, 2026, torch.device("cpu"))
    _seed_model_params(dspark, 2027, torch.device("cpu"))
    gen = torch.Generator().manual_seed(999)
    for sub_model in (lm.model, dspark.model):
        for raw_layer in sub_model.layers:
            layer = cast(DeepseekV41DecoderLayer, raw_layer)
            for param in (
                layer.hc_attn_fn,
                layer.hc_ffn_fn,
                layer.hc_attn_base,
                layer.hc_ffn_base,
                layer.hc_attn_scale,
                layer.hc_ffn_scale,
            ):
                param.data.copy_(
                    torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.02
                )
            attn = layer.attn
            w_fp8 = (
                torch.randn(attn.wo_a.weight.shape, generator=gen, dtype=torch.float32)
                * 0.05
            ).to(torch.float8_e4m3fn)
            attn.wo_a.weight = nn.Parameter(w_fp8, requires_grad=False)
            attn.wo_a.weight_scale = nn.Parameter(
                torch.full((attn.wo_a.weight.shape[0],), 0.05, dtype=torch.float32),
                requires_grad=False,
            )
            attn.process_weights_after_loading(torch.bfloat16)
        sub_model.finalize_mhc_broadcast_weights()

    # Bind via real KVCacheManager -> DsV41KVCacheAllocator (1-bank pools) and drive
    # AttentionMetadataBuilder with CircularBufferSpec inactive-request clamping!
    runner = _RunnerTestHarness(vcfg, torch.device("cpu"))
    mgr = KVCacheManager(runner)
    static_ctx = vcfg.compilation_config.static_forward_context
    specs = mgr.get_kv_cache_spec()
    groups = kv_cache_utils.get_kv_cache_groups(vcfg, specs)
    kv_cfg = kv_cache_utils.get_kv_cache_config_from_groups(
        vcfg, groups, available_memory=32 * 1024 * 1024
    )
    with set_vllm_model_wrapper_context(mesh=cast(Any, None)):
        mgr.initialize_kv_cache(kv_cfg)

    # Drive real AttentionMetadataBuilder with num_reqs=1 < target_num_reqs=4 on
    # CircularBufferSpec to verify block-0 clamping keeps raw[0] == 0 across
    # all 5 writers + DSpark context KV on warmup.
    state_group_id, state_group = next(
        (idx, grp)
        for idx, grp in enumerate(kv_cfg.kv_cache_groups)
        if isinstance(
            grp.kv_cache_spec.first_spec
            if isinstance(grp.kv_cache_spec, UniformTypeKVCacheSpecs)
            else grp.kv_cache_spec,
            CircularBufferSpec,
        )
    )
    state_table = runner.input_batch.block_table[state_group_id].get_cpu_tensor()
    state_table[0, 0] = 1
    state_table[1:, :] = 9
    builder = AttentionMetadataBuilder(
        kv_cache_spec=state_group.kv_cache_spec,
        layer_names=state_group.layer_names,
        vllm_config=vcfg,
        device=torch.device("cpu"),
        runner=runner,
        kv_cache_group_id=state_group_id,
    )
    runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(  # noqa: SLF001 -- runner harness ctx required by AttentionMetadataBuilder.build
        num_reqs=1,
        start_index=0,
        use_max_model_len=False,
        seq_lens=torch.tensor([4, 0, 0, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32),
        request_distribution=torch.zeros(3, dtype=torch.int32),
        position_ids_override=None,
        query_start_loc_cpu=(0, 4, 4, 4, 4),
        seq_lens_cpu=(4, 0, 0, 0),
        prompt_lens_cpu=(4, 0, 0, 0),
        replay_starts_cpu=None,
        staged_block_tables=None,
    )
    common_md = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32),
        seq_lens=torch.tensor([4, 0, 0, 0], dtype=torch.int32),
        num_reqs=4,
        num_actual_tokens=4,
        max_query_len=4,
        max_seq_len=4,
        block_table_tensor=torch.zeros((4, 4), dtype=torch.int32),
        slot_mapping=torch.zeros(16, dtype=torch.int64),
    )
    built_state_md = builder.build(0, common_md)
    assert built_state_md.block_tables is not None
    state_bt_2d = built_state_md.block_tables.reshape(4, -1)
    assert int(state_bt_2d[0, 0].item()) == 1
    assert state_bt_2d[1:].eq(0).all()

    warmup_md: dict[str, AttentionMetadata] = {}
    for group in kv_cfg.kv_cache_groups:
        for layer_name in group.layer_names:
            warmup_md[layer_name] = AttentionMetadata(
                input_positions=torch.zeros(16, dtype=torch.int32),
                block_tables=torch.zeros((4, 4), dtype=torch.int32),
                seq_lens=torch.tensor([4, 0, 0, 0], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32),
                request_distribution=torch.zeros(3, dtype=torch.int32),
                query_start_loc_cpu=(0, 4, 4, 4, 4),
                seq_lens_cpu=(4, 0, 0, 0),
                prompt_lens_cpu=(4, 0, 0, 0),
                replay_starts_cpu=None,
            )
    warmup_md[lm.model.layers[1].attn.compressor.state_cache.prefix] = built_state_md
    for raw_layer in lm.model.layers:
        attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
        warmup_md.setdefault(attn.prefix, warmup_md[attn.swa_cache_layer.prefix])
    for raw_layer in dspark.model.layers:
        attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
        warmup_md.setdefault(attn.prefix, warmup_md[attn.swa_cache_layer.prefix])

    with (
        set_vllm_model_wrapper_context(mesh=cast(Any, None)),
        fc_mod.override_forward_context(
            ForwardContext(
                no_compile_layers={}, attn_metadata=warmup_md, slot_mapping={}
            )
        ),
    ):
        _, aux_w = cast(
            tuple[torch.Tensor, list[torch.Tensor]],
            lm(
                torch.zeros(16, dtype=torch.int32),
                torch.zeros(16, dtype=torch.int32),
            ),
        )
        d_metas_w = [
            warmup_md[cast(DeepseekV41DecoderLayer, lyr).attn.swa_cache_layer.prefix]
            for lyr in dspark.model.layers
        ]
        dspark.precompute_and_store_context_kv(
            torch.cat(aux_w, dim=-1), torch.zeros(16, dtype=torch.int32), d_metas_w
        )
        dspark.model(
            torch.zeros(16, dtype=torch.int32), torch.zeros(16, dtype=torch.int32)
        )
    for raw in runner.kv_cache_raw_tensors:
        assert int((raw[0] != 0).sum()) == 0

    # Re-bind target + draft caches to single-bank pools and run full
    # cold prefill -> warm decode -> SWA-evicted CED bounded replay -> DSpark verify
    # & partial rejection rollback on NaN-poisoned recycled blocks zeroed via
    # CompressorStateCache.zero_blocks.
    torchtpu_root._patch_dflash_sliding_window_retained_tokens()  # noqa: SLF001 -- exercise runner retained-token patch against real DSpark SWACache spec
    dspark_l0 = cast(DeepseekV41DecoderLayer, dspark.model.layers[0])
    swa_spec = dspark_l0.attn.swa_cache_layer.get_kv_cache_spec(vcfg)
    spec_map = {"dspark.l0.swa": swa_spec}
    kv_cache_utils.get_kv_cache_groups(vcfg, spec_map)
    assert spec_map["dspark.l0.swa"].extra_retained_tokens == 6
    swa_mgr = cast(Any, SimpleNamespace(sliding_window=32, extra_retained_tokens=6))

    stride_b, n_blk = 131072, 32
    pool = torch.zeros((n_blk * 256, ROW_WORDS), dtype=torch.int32)
    rope_pool = torch.zeros((n_blk * 64, ROW_WORDS), dtype=torch.int32)

    for is_draft, sub_model in ((False, lm.model), (True, dspark.model)):
        for idx_l, raw_layer in enumerate(sub_model.layers):
            attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
            swa_off = 32768 if is_draft else idx_l * 32768
            attn.swa_cache_layer.bind_kv_cache(
                torch.zeros((1, 32, 512), dtype=torch.bfloat16).expand(n_blk, -1, -1),
                raw_cache=pool,
                layout=((n_blk, 32, 512), torch.bfloat16, stride_b, swa_off),
            )
            if attn.compressor is not None:
                mla_off = 0 if idx_l == 1 else 65536
                attn.bind_kv_cache(
                    torch.zeros((1, 64, 512), dtype=torch.uint8).expand(n_blk, -1, -1),
                    raw_cache=pool,
                    layout=((n_blk, 64, 512), torch.uint8, stride_b, mla_off),
                    rope_pool=rope_pool,
                )
                static_ctx[attn.compressor.k_cache_prefix].bind_kv_cache(
                    torch.zeros((1, 64, 512), dtype=torch.uint8).expand(n_blk, -1, -1),
                    raw_cache=pool,
                    layout=((n_blk, 64, 512), torch.uint8, stride_b, mla_off),
                    rope_pool=rope_pool,
                )
                if attn.compressor.state_cache is not None:
                    attn.compressor.state_cache.bind_kv_cache(
                        torch.zeros((1, 8, 1024), dtype=torch.float32).expand(
                            n_blk, -1, -1
                        ),
                        raw_cache=pool,
                        layout=((n_blk, 8, 1024), torch.float32, stride_b, 65536),
                    )
            if attn.indexer is not None and attn.indexer.owns_k:
                idx_off = (idx_l - 1) * 32768
                attn.indexer.k_cache.bind_kv_cache(
                    torch.zeros((1, 128, 128), dtype=torch.bfloat16).expand(
                        n_blk, -1, -1
                    ),
                    raw_cache=pool,
                    layout=((n_blk, 128, 128), torch.bfloat16, stride_b, idx_off),
                )

    def _build_md(
        *,
        n_reqs_padded: int,
        seq_lens: list[int],
        qsl: list[int],
        prompt_lens: list[int],
        replay_starts: list[int] | None,
        swa_bts: list[list[int]],
        comp_bts: list[int],
        mla1_bts: list[list[int]],
        mla2_bts: list[list[int]],
        idx1_bts: list[list[int]],
        idx2_bts: list[list[int]],
        idx3_bts: list[list[int]],
        dspark_bts: list[list[int]],
    ) -> dict[str, Any]:
        n_live = len(seq_lens)
        sl_p = tuple(seq_lens + [0] * (n_reqs_padded - n_live))
        qsl_p = tuple(qsl + [qsl[-1]] * (n_reqs_padded - n_live))
        pl_p = tuple(prompt_lens + [0] * (n_reqs_padded - n_live))
        rs_p = (
            None
            if replay_starts is None
            else tuple(replay_starts + [0] * (n_reqs_padded - n_live))
        )

        def _mk(rows_2d: list[list[int]], width: int) -> AttentionMetadata:
            bt = torch.zeros((n_reqs_padded, width), dtype=torch.int32)
            for row_i, row in enumerate(rows_2d):
                for col_i, blk_id in enumerate(row):
                    bt[row_i, col_i] = blk_id
            return AttentionMetadata(
                input_positions=torch.zeros(1, dtype=torch.int32),
                block_tables=bt,
                seq_lens=torch.tensor(sl_p, dtype=torch.int32),
                query_start_loc=torch.tensor(qsl_p, dtype=torch.int32),
                request_distribution=torch.zeros(3, dtype=torch.int32),
                query_start_loc_cpu=qsl_p,
                seq_lens_cpu=sl_p,
                prompt_lens_cpu=pl_p,
                replay_starts_cpu=rs_p,
            )

        md: dict[str, Any] = {}
        for idx_l, raw_layer in enumerate(lm.model.layers):
            attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
            m_swa = _mk(swa_bts, 4)
            md[attn.swa_cache_layer.prefix] = md[attn.prefix] = m_swa
            if attn.compressor is not None:
                m_mla = _mk(mla2_bts if attn.compress_ratio == 2 else mla1_bts, 4)
                md[attn.compressor.k_cache_prefix] = m_mla
                if attn.compressor.state_cache is not None:
                    md[attn.compressor.state_cache.prefix] = _mk(
                        [[blk] for blk in comp_bts], 2
                    )
            if attn.indexer is not None and attn.indexer.owns_k:
                idx_rows = (
                    idx2_bts
                    if attn.indexer.compress_ratio == 2
                    else (idx1_bts if idx_l == 2 else idx3_bts)
                )
                md[attn.indexer.k_cache.prefix] = _mk(idx_rows, 4)
        for raw_layer in dspark.model.layers:
            attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
            md[attn.swa_cache_layer.prefix] = md[attn.prefix] = _mk(dspark_bts, 4)
        return md

    g_nan = torch.Generator().manual_seed(42)
    comp_blk = (
        (torch.randn((8, 1024), generator=g_nan, dtype=torch.float32) * 3.0)
        .view(torch.int32)
        .reshape(64, ROW_WORDS)
        .repeat(4, 1)
        .clone()
    )
    lat_outlier = (
        torch.randn((64, 512), generator=g_nan, dtype=torch.float32) * 140.0
    ).bfloat16()
    nope_w = _ref_pack_fp8_kv_rows(lat_outlier)[0]
    mla_blk = nope_w.repeat(4, 1)
    assert torch.isnan(comp_blk.view(torch.bfloat16)).any()
    assert torch.isnan(mla_blk.view(torch.bfloat16)).any()

    torch.manual_seed(77)
    plen = 59
    prompt_ids = torch.randint(1, 50, (plen,), dtype=torch.int32)
    seen_decoder_lens: list[int] = []
    orig_dec_stage = lm.model.decoder_stage.forward

    def _spy_dec_stage(*args: Any, **kwargs: Any) -> Any:
        seen_decoder_lens.append(args[1].shape[0])
        return orig_dec_stage(*args, **kwargs)

    monkeypatch.setattr(lm.model.decoder_stage, "forward", _spy_dec_stage)

    def _run_step(
        tok_ids: list[int],
        tok_pos: list[int],
        seq_l: int,
        r_start: int,
        bucket: int,
        *,
        run_dspark_ctx: bool = False,
        prev_tokens: list[int] | None = None,
    ) -> torch.Tensor:
        ids_buf = torch.zeros(bucket, dtype=torch.int32)
        ids_buf[: len(tok_ids)] = torch.tensor(tok_ids, dtype=torch.int32)
        pos_buf = torch.zeros(bucket, dtype=torch.int32)
        pos_buf[: len(tok_pos)] = torch.tensor(tok_pos, dtype=torch.int32)
        lookback = torch.full((4, lm.token_lookback_depth), -1, dtype=torch.int32)
        if prev_tokens:
            for col in range(min(lm.token_lookback_depth, len(prev_tokens))):
                lookback[0, col] = int(prev_tokens[-1 - col])
        num_comp = seq_l - len(tok_ids)
        skip_blks = SlidingWindowManager.get_num_skipped_tokens(swa_mgr, num_comp) // 32
        swa_row = [
            0 if col < skip_blks else blk for col, blk in enumerate([1, 17, 18, 0])
        ]
        ds_row = [
            0 if col < skip_blks else blk for col, blk in enumerate([2, 19, 20, 0])
        ]
        md = _build_md(
            n_reqs_padded=4,
            seq_lens=[seq_l],
            qsl=[0, len(tok_ids)],
            prompt_lens=[plen],
            replay_starts=[r_start],
            swa_bts=[swa_row],
            comp_bts=[16],
            mla1_bts=[[4, 22, 0, 0]],
            mla2_bts=[[3, 21, 0, 0]],
            idx1_bts=[[23, 0, 0, 0]],
            idx2_bts=[[5, 0, 0, 0]],
            idx3_bts=[[24, 0, 0, 0]],
            dspark_bts=[ds_row],
        )
        with (
            set_vllm_model_wrapper_context(mesh=cast(Any, None)),
            fc_mod.override_forward_context(
                ForwardContext(no_compile_layers={}, attn_metadata=md, slot_mapping={})
            ),
        ):
            h_out, aux_out = cast(
                tuple[torch.Tensor, list[torch.Tensor]],
                lm(ids_buf, pos_buf, lookback_token_ids=lookback),
            )
            assert not torch.isnan(h_out).any()
            if run_dspark_ctx:
                d_metas = [
                    md[cast(DeepseekV41DecoderLayer, lyr).attn.swa_cache_layer.prefix]
                    for lyr in dspark.model.layers
                ]
                dspark.precompute_and_store_context_kv(
                    torch.cat(aux_out, dim=-1), pos_buf, d_metas
                )
            logits = lm.compute_logits(h_out[: len(tok_ids)])
            assert logits is not None
            return logits.float().detach().clone()

    # Clean reference trajectory.
    prompt_list = prompt_ids.tolist()
    _run_step(prompt_list, list(range(plen)), plen, 0, 64, run_dspark_ctx=True)
    step1_draft = [7, 8, 9, 21, 22, 23]
    step2_true = [31, 32, 33, 34, 35, 36]
    s1_ref = torch.cat(
        [
            _run_step(
                [tid],
                [59 + k],
                60 + k,
                0,
                16,
                run_dspark_ctx=True,
                prev_tokens=prompt_list + step1_draft[:k],
            )
            for k, tid in enumerate(step1_draft[:3])
        ],
        dim=0,
    )
    s2_ref = torch.cat(
        [
            _run_step(
                [tid],
                [62 + k],
                63 + k,
                0,
                16,
                run_dspark_ctx=True,
                prev_tokens=prompt_list + step1_draft[:3] + step2_true[:k],
            )
            for k, tid in enumerate(step2_true)
        ],
        dim=0,
    )

    # Candidate trajectory on dirty non-zero recycled blocks with block 0 preserved
    # as all-zero and recycled blocks zeroed via CompressorStateCache.zero_blocks.
    for blk_i in range(1, n_blk):
        src = comp_blk if (blk_i % 2 == 0) else mla_blk
        pool[blk_i * 256 : (blk_i + 1) * 256] = src
    pool[16 * 256 : 17 * 256] = mla_blk
    layer1_comp = cast(DeepseekV41DecoderLayer, lm.model.layers[1]).attn.compressor
    assert layer1_comp is not None
    comp_sc = layer1_comp.state_cache
    assert comp_sc is not None
    comp_sc.zero_blocks([16])
    assert int((pool[16 * 256 : 17 * 256] != 0).sum()) == 0

    _run_step(prompt_list[:48], list(range(48)), 48, 0, 64)
    pool[16 * 256 : 17 * 256] = mla_blk
    comp_sc.zero_blocks([16])
    for blk_id in (1, 2):
        pool[blk_id * 256 : (blk_id + 1) * 256] = mla_blk
    for blk_id in (17, 18, 19, 20):
        pool[blk_id * 256 : (blk_id + 1) * 256] = comp_blk

    seen_decoder_lens.clear()
    _run_step(
        prompt_list[16:],
        list(range(16, plen)),
        plen,
        16,
        64,
        run_dspark_ctx=True,
        prev_tokens=prompt_list[:16],
    )
    # Work-proportional scaling: encoder ran on 64-token bucket, decoder narrowed to 32!
    assert seen_decoder_lens[-1] == 32
    s1_ver_all = _run_step(
        step1_draft,
        list(range(59, 65)),
        65,
        16,
        16,
        run_dspark_ctx=True,
        prev_tokens=prompt_list,
    )
    s2_ver = _run_step(
        step2_true,
        list(range(62, 68)),
        68,
        16,
        16,
        run_dspark_ctx=True,
        prev_tokens=prompt_list + step1_draft[:3],
    )
    s1_ver = s1_ver_all[:3]

    assert (s1_ref - s1_ver).abs().max().item() < 5e-2
    assert (s2_ref - s2_ver).abs().max().item() < 5e-2
    assert torch.equal(s1_ref.argmax(-1), s1_ver.argmax(-1))
    assert torch.equal(s2_ref.argmax(-1), s2_ver.argmax(-1))
    assert int((pool[:256] != 0).sum()) == 0
    assert int((rope_pool[:64] != 0).sum()) == 0


@pytest.mark.tpu_test
def test_should_match_tpu7x_and_cpu_for_composed_model_and_dspark(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch_tpu  # noqa: F401, PLC0415 -- TPU-only test

    request.getfixturevalue("dist_ctx")
    _patch_real_cpu_layers(monkeypatch, patch_ops=False)

    def _run_on_device(
        dev: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vcfg = _make_real_dsv41_vllm_config(
            num_hidden_layers=4,
            num_nextn_predict_layers=1,
            compress_ratios=[0, 2, 1, 0, 0],
            kv_source_layer_ids=[1, 2],
            index_source_layer_ids=[1, 2],
            candidate_source_layer_id=1,
            dspark_target_layer_ids=[2, 3],
            sliding_window=128,
            block_size=16,
            hidden_size=128,
            num_attention_heads=16,
            o_groups=2,
            o_lora_rank=128,
            max_model_len=64,
            max_num_batched_tokens=16,
            num_speculative_tokens=2,
        )
        vcfg.device_config = DeviceConfig(device="tpu" if dev.type == "tpu" else "cpu")
        vcfg.compilation_config.compile_sizes = [8]
        cpu_dev = torch.device("cpu")
        with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
            torch.manual_seed(2026)
            lm = DeepseekV41ForCausalLM(vllm_config=vcfg, prefix="model")
            lm.set_aux_hidden_state_layers((3, 4))
            torch.manual_seed(2027)
            dspark = DSparkDeepseekV41ForCausalLM(vllm_config=vcfg, prefix="draft")
            dspark.embed_tokens = lm.model.embed_tokens
            dspark.model.embed_tokens = lm.model.embed_tokens

        _seed_model_params(lm, 2026, cpu_dev)
        _seed_model_params(dspark, 2027, cpu_dev)
        gen = torch.Generator().manual_seed(999)
        for sub_model in (lm.model, dspark.model):
            for raw_layer in sub_model.layers:
                layer = cast(DeepseekV41DecoderLayer, raw_layer)
                for param in (
                    layer.hc_attn_fn,
                    layer.hc_ffn_fn,
                    layer.hc_attn_base,
                    layer.hc_ffn_base,
                    layer.hc_attn_scale,
                    layer.hc_ffn_scale,
                ):
                    vals = torch.randn(param.shape, generator=gen, dtype=torch.float32)
                    param.data.copy_(vals * 0.02)
                attn = layer.attn
                w_fp8 = (
                    torch.randn(
                        attn.wo_a.weight.shape, generator=gen, dtype=torch.float32
                    )
                    * 0.05
                ).to(torch.float8_e4m3fn)
                attn.wo_a.weight = nn.Parameter(w_fp8, requires_grad=False)
                attn.wo_a.weight_scale = nn.Parameter(
                    torch.full(
                        (attn.wo_a.weight.shape[0],),
                        0.05,
                        dtype=torch.float32,
                    ),
                    requires_grad=False,
                )
                attn.process_weights_after_loading(torch.bfloat16)
            sub_model.finalize_mhc_broadcast_weights()

        lm.to(dev)
        dspark.to(dev)
        for sub_model in (lm.model, dspark.model):
            sub_model.topk_indices_buffer = sub_model.topk_indices_buffer.to(dev)
            if isinstance(sub_model, DeepseekV41Model):
                c_buf = sub_model.candidate_block_buffer
                sub_model.candidate_block_buffer = (
                    None if c_buf is None else c_buf.to(dev)
                )
            for raw_layer in sub_model.layers:
                attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
                attn.topk_indices_buffer = sub_model.topk_indices_buffer
                if isinstance(sub_model, DeepseekV41Model):
                    attn.candidate_block_buffer = sub_model.candidate_block_buffer
                if dev.type == "tpu":
                    relayout_rope_caches(attn)
                if attn.indexer is not None:
                    attn.indexer.topk_indices_buffer = sub_model.topk_indices_buffer
                    attn.indexer.indexer_op.topk_indices_buffer = (
                        sub_model.topk_indices_buffer
                    )
                    if isinstance(sub_model, DeepseekV41Model):
                        attn.indexer.indexer_op.candidate_blocks = (
                            sub_model.candidate_block_buffer
                        )

        runner = _RunnerTestHarness(vcfg, dev)
        mgr = KVCacheManager(runner)
        specs = mgr.get_kv_cache_spec()
        groups = kv_cache_utils.get_kv_cache_groups(vcfg, specs)
        kv_cfg = kv_cache_utils.get_kv_cache_config_from_groups(
            vcfg, groups, available_memory=32 * 1024 * 1024
        )
        with set_vllm_model_wrapper_context(mesh=cast(Any, None)):
            mgr.initialize_kv_cache(kv_cfg)

        next_bid = 1
        meta_dict: dict[str, AttentionMetadata] = {}
        for group in kv_cfg.kv_cache_groups:
            g_bt = torch.tensor(
                [[next_bid], [next_bid + 1]], dtype=torch.int32, device=dev
            )
            next_bid += 2
            g_meta = AttentionMetadata(
                input_positions=torch.tensor(
                    [0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32, device=dev
                ),
                block_tables=g_bt,
                seq_lens=torch.tensor([4, 4], dtype=torch.int32, device=dev),
                query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32, device=dev),
                request_distribution=torch.zeros(3, dtype=torch.int32, device=dev),
                query_start_loc_cpu=(0, 4, 8),
                seq_lens_cpu=(4, 4),
                prompt_lens_cpu=(4, 4),
                replay_starts_cpu=None,
            )
            for layer_name in group.layer_names:
                meta_dict[layer_name] = g_meta
        for sub_model in (lm.model, dspark.model):
            for raw_layer in sub_model.layers:
                attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
                if (
                    attn.prefix not in meta_dict
                    and attn.compressed_cache_prefix in meta_dict
                ):
                    meta_dict[attn.prefix] = meta_dict[attn.compressed_cache_prefix]
                meta_dict.setdefault(
                    attn.prefix, meta_dict[attn.swa_cache_layer.prefix]
                )

        ids = torch.tensor([1, 2, 3, 2, 5, 2, 7, 2], dtype=torch.int32, device=dev)
        pos = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32, device=dev)
        with (
            set_vllm_model_wrapper_context(mesh=cast(Any, None)),
            fc_mod.override_forward_context(
                ForwardContext(
                    no_compile_layers={}, attn_metadata=meta_dict, slot_mapping={}
                )
            ),
        ):
            out, aux = cast(tuple[torch.Tensor, list[torch.Tensor]], lm(ids, pos))
            d_metas = [
                meta_dict[
                    cast(DeepseekV41DecoderLayer, lyr).attn.swa_cache_layer.prefix
                ]
                for lyr in dspark.model.layers
            ]
            dspark.precompute_and_store_context_kv(torch.cat(aux, dim=-1), pos, d_metas)
            d_out = dspark(ids, pos)
            d_out_kw = dspark.model(input_ids=ids, positions=pos)

        for raw in runner.kv_cache_raw_tensors:
            assert int((raw[0].cpu() != 0).sum()) == 0
        return out.cpu(), aux[0].cpu(), d_out.cpu(), d_out_kw.cpu()

    with monkeypatch.context() as mp:
        mp.setattr(current_platform, "device_name", "cpu")
        mp.setattr(current_platform, "device_type", "cpu")
        _patch_real_cpu_layers(mp, patch_ops=True)
        _install_stub_dsv41_ops(mp)
        out_cpu, aux_cpu, d_cpu, d_kw_cpu = _run_on_device(torch.device("cpu"))

    out_tpu, aux_tpu, d_tpu, d_kw_tpu = _run_on_device(torch.device("tpu:0"))
    for got, ref in (
        (out_tpu, out_cpu),
        (aux_tpu, aux_cpu),
        (d_tpu, d_cpu),
        (d_kw_tpu, d_kw_cpu),
    ):
        assert torch.isfinite(got).all() and torch.isfinite(ref).all()
        cos = torch.nn.functional.cosine_similarity(
            got.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.998, f"TPU7x vs CPU cosine similarity {cos:.6f}"
        torch.testing.assert_close(got, ref, rtol=1.5e-1, atol=2.0e-1)
    assert torch.equal(d_tpu, d_kw_tpu)
