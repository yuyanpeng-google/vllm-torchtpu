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
"""Registration, config normalization, and composed E2E tests for DeepSeek-V4.1."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import vllm.forward_context as fc_mod
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.model_arch import ModelArchitectureConfig
from vllm.forward_context import ForwardContext
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    DeepseekV4ForCausalLMConfig,
)
from vllm.models.deepseek_v41 import quant_config as upstream_qcfg
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.core import kv_cache_planning

from tests.models.vllm.deepseek_v41 import test_model_dspark as tmd
from vllm_torchtpu.layers.adapter import quantization as tpu_quant
from vllm_torchtpu.layers.adapter.quantization.deepseek_v4_fp8 import (
    VllmDeepseekV4Fp8Config,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models import vllm as vllm_models
from vllm_torchtpu.models.vllm.deepseek_v41 import (
    DeepseekV41DecoderLayer,
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
    DSparkDeepseekV41ForCausalLM,
)
from vllm_torchtpu.models.vllm.deepseek_v41 import dspark as dsv41_dspark_mod
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.utils import relayout_rope_caches
from vllm_torchtpu.spec_decode.dspark import DSparkProposer

cpu_dist_ctx = tmd.cpu_dist_ctx
stub_dsv41_ops = tmd.stub_dsv41_ops


def _registry_model_config(vcfg: Any) -> ModelConfig:
    mc = vcfg.model_config
    mc.model_impl = "auto"
    mc.runner_type = "generate"
    mc.convert_type = "none"
    return cast(ModelConfig, mc)


def _check_tpu_platform_blhnc(monkeypatch: pytest.MonkeyPatch) -> str | None:
    model_cfg = MagicMock(spec=ModelConfig)
    model_cfg.tokenizer = "deepseek-ai/DeepSeek-V4"
    model_cfg.architectures = ["DeepseekV41ForCausalLM"]
    model_cfg.architecture = "DeepseekV41ForCausalLM"
    model_cfg.get_head_size.return_value = 512
    model_cfg.max_model_len = 2048
    model_cfg.is_multimodal_model = False
    model_cfg.is_hybrid = False
    model_cfg.is_attention_free = False
    model_cfg.use_mla = True
    model_cfg.hf_text_config = SimpleNamespace(model_type="deepseek_v41")

    with (
        monkeypatch.context() as mp,
        patch.object(TpuPlatform, "uses_host_device_handling", return_value=True),
        patch("vllm_torchtpu.patch_registry.apply"),
    ):
        mp.setattr(TpuPlatform, "_prepare_singlehost_tpu_env", lambda *a, **k: None)
        vcfg = VllmConfig()
        vcfg.model_config = model_cfg
        vcfg.cache_config = CacheConfig()
        TpuPlatform.check_and_update_config(vcfg)
        return vcfg.cache_config.kv_cache_layout


def test_should_register_dsv41_lazily_without_importing_model_in_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[4]
    init_path = repo_root / "src/vllm_torchtpu/models/vllm/__init__.py"
    dflash_path = repo_root / "src/vllm_torchtpu/spec_decode/dflash.py"
    dspark_path = repo_root / "src/vllm_torchtpu/spec_decode/dspark.py"
    dspark_test_path = repo_root / "tests/spec_decode/test_dspark.py"

    for checked in (
        init_path,
        dflash_path,
        dspark_path,
        dspark_test_path,
        Path(__file__).resolve(),
    ):
        assert ("pragma: " + "no cover") not in checked.read_text(encoding="utf-8")

    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "deepseek_v41" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert "deepseek_v41" not in node.module

    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["PJRT_DEVICE"] = "CPU"
    env["TPU_SKIP_MDS_QUERY"] = "true"
    env.setdefault("TPU_ACCELERATOR_TYPE", "tpu7x")
    env.setdefault("TPU_NAME", "dsv41-ut")
    env.setdefault("TPU_WORKER_ID", "0")
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root}"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, vllm_torchtpu.runner.kv_cache_manager, "
                "vllm_torchtpu.runner.tpu_runner; "
                "from vllm_torchtpu.models.vllm import register_models; "
                "register_models(); "
                "assert 'vllm_torchtpu.models.vllm.deepseek_v41' not in sys.modules"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    vllm_models.register_models()
    mc = _registry_model_config(
        SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace()))
    )
    cls_main, _ = ModelRegistry.resolve_model_cls(["DeepseekV41ForCausalLM"], mc)
    cls_draft, _ = ModelRegistry.resolve_model_cls(["DSparkV41DraftModel"], mc)
    assert cls_main is DeepseekV41ForCausalLM
    assert cls_draft is DSparkDeepseekV41ForCausalLM

    called: list[tuple[object, object]] = []
    monkeypatch.setattr(
        vllm_models,
        "update_gqa_head_padding_config",
        lambda m_c, p_c: called.append((m_c, p_c)),
    )
    qwen_cfg = MODELS_CONFIG_MAP["Qwen2ForCausalLM"]
    dummy_vcfg = cast(
        VllmConfig, SimpleNamespace(model_config="mc", parallel_config="pc")
    )
    qwen_cfg.verify_and_update_config(dummy_vcfg)
    assert called == [("mc", "pc")]


def _make_real_dsv41_quant_model_config() -> ModelConfig:
    hf_cfg = DeepseekV41Config(
        architectures=["DeepseekV41ForCausalLM"],
        quantization_config={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "weight_block_size": [32, 32],
            "expert_dtype": "fp4",
        },
    )
    mc = object.__new__(ModelConfig)
    mc.model = "deepseek-v41"
    mc.hf_config = hf_cfg
    mc.hf_text_config = hf_cfg
    mc.hf_image_config = None
    mc.revision = None
    mc.quantization = None
    mc.allow_deprecated_quantization = False
    mc.multimodal_config = None
    mc.model_impl = "auto"
    mc.runner_type = "generate"
    mc.convert_type = "none"
    mc.model_arch_config = mc.get_model_arch_config()
    return mc


def test_should_refresh_model_arch_config_and_resolve_deepseek_v4_fp8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vllm_models.register_models()
    dsv41_cfg = MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"]

    mc_upstream = _make_real_dsv41_quant_model_config()
    assert isinstance(mc_upstream.model_arch_config, ModelArchitectureConfig)
    DeepseekV4ForCausalLMConfig.verify_and_update_model_config(mc_upstream)
    mc_upstream._verify_quantization()  # noqa: SLF001 -- real upstream ModelConfig quantization consumer
    assert mc_upstream.model_arch_config.quantization_config is not None
    assert mc_upstream.model_arch_config.quantization_config["quant_method"] == "fp8"
    assert mc_upstream.quantization == "fp8"

    mc_tpu = _make_real_dsv41_quant_model_config()
    stale_arch = mc_tpu.model_arch_config
    dsv41_cfg.verify_and_update_model_config(mc_tpu)
    assert mc_tpu.hf_config.quantization_config["quant_method"] == "deepseek_v4_fp8"
    assert (
        mc_tpu.hf_text_config.quantization_config["quant_method"] == "deepseek_v4_fp8"
    )
    assert mc_tpu.model_arch_config is not stale_arch
    assert isinstance(mc_tpu.model_arch_config, ModelArchitectureConfig)
    assert mc_tpu.model_arch_config.quantization_config is not None
    assert (
        mc_tpu.model_arch_config.quantization_config["quant_method"]
        == "deepseek_v4_fp8"
    )
    mc_tpu._verify_quantization()  # noqa: SLF001 -- real upstream ModelConfig quantization consumer
    assert mc_tpu.quantization == "deepseek_v4_fp8"

    resolved_method = upstream_qcfg.DeepseekV4FP8Config.override_quantization_method(
        mc_tpu.model_arch_config.quantization_config,
        user_quant=None,
        hf_config=mc_tpu.hf_config,
    )
    assert resolved_method == "deepseek_v4_fp8"
    vcfg = SimpleNamespace(
        model_config=SimpleNamespace(
            model="deepseek-v41",
            revision=None,
            dtype=torch.bfloat16,
            quantization=mc_tpu.quantization,
            quantization_config=None,
            hf_config=mc_tpu.hf_config,
        ),
        load_config=SimpleNamespace(),
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
        additional_config={},
    )
    q_cfg = tpu_quant.get_tpu_quantization_config(cast(VllmConfig, vcfg))
    assert isinstance(q_cfg, VllmDeepseekV4Fp8Config)
    assert _check_tpu_platform_blhnc(monkeypatch) == "BLHNC"


def _build_4l_vllm_config(dev: torch.device) -> VllmConfig:
    vcfg = tmd._make_real_dsv41_vllm_config(  # noqa: SLF001 -- reuse canonical 4L DSv4.1 fixture factory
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
    hf_cfg = vcfg.model_config.hf_config
    hf_cfg.dspark_noise_token_id = 7
    hf_cfg.dspark_block_size = 2
    vcfg.speculative_config.draft_tensor_parallel_size = 1
    vcfg.speculative_config.draft_sample_method = "greedy"
    vcfg.speculative_config.enable_adaptive_verification = False
    vcfg.speculative_config.dspark_draft_topk = None
    return vcfg


def _run_composed_4l_roundtrip(
    vcfg: VllmConfig,
    dev: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    vllm_models.register_models()
    dsv41_cfg = MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"]
    mc = _registry_model_config(vcfg)
    hf_cfg = vcfg.model_config.hf_config
    probe_mc = _make_real_dsv41_quant_model_config()
    dsv41_cfg.verify_and_update_model_config(probe_mc)
    probe_mc._verify_quantization()  # noqa: SLF001 -- real upstream ModelConfig quantization consumer
    assert probe_mc.quantization == "deepseek_v4_fp8"

    cls_main, _ = ModelRegistry.resolve_model_cls(["DeepseekV41ForCausalLM"], mc)
    cls_draft, _ = ModelRegistry.resolve_model_cls(["DSparkV41DraftModel"], mc)
    assert cls_main is DeepseekV41ForCausalLM
    assert cls_draft is DSparkDeepseekV41ForCausalLM

    cpu_dev = torch.device("cpu")
    with set_current_vllm_config(vcfg), set_default_torch_dtype(torch.bfloat16):
        torch.manual_seed(2026)
        lm = cast(DeepseekV41ForCausalLM, cls_main(vllm_config=vcfg, prefix="model"))
        lm.set_aux_hidden_state_layers((3, 4))
        torch.manual_seed(2027)
        dspark = cast(
            DSparkDeepseekV41ForCausalLM, cls_draft(vllm_config=vcfg, prefix="draft")
        )
        dspark.embed_tokens = lm.model.embed_tokens
        dspark.model.embed_tokens = lm.model.embed_tokens
        dspark.lm_head = lm.lm_head

    tmd._seed_model_params(lm, 2026, cpu_dev)  # noqa: SLF001 -- reuse deterministic seed helper
    tmd._seed_model_params(dspark, 2027, cpu_dev)  # noqa: SLF001 -- reuse deterministic seed helper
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

    lm.to(dev)
    dspark.to(dev)
    for sub_model in (lm.model, dspark.model):
        sub_model.topk_indices_buffer = sub_model.topk_indices_buffer.to(dev)
        if isinstance(sub_model, DeepseekV41Model):
            c_buf = sub_model.candidate_block_buffer
            sub_model.candidate_block_buffer = None if c_buf is None else c_buf.to(dev)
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

    runner = tmd._RunnerTestHarness(vcfg, dev)  # noqa: SLF001 -- reuse KVCacheManager test harness
    mgr = KVCacheManager(runner)
    v4_alloc_spy = MagicMock(
        side_effect=AssertionError("DsV4KVCacheAllocator must not run for DSv4.1")
    )
    monkeypatch.setattr(mgr, "ds_v4", v4_alloc_spy)
    specs = mgr.get_kv_cache_spec()
    groups = kv_cache_planning.get_kv_cache_groups(vcfg, specs)
    kv_cfg = kv_cache_planning.get_kv_cache_config_from_groups(
        vcfg, groups, available_memory=32 * 1024 * 1024
    )
    with set_vllm_model_wrapper_context(mesh=cast(Any, None)):
        mgr.initialize_kv_cache(kv_cfg)
    v4_alloc_spy.assert_not_called()
    assert runner.ds_v41_zero_owner is not None

    next_bid = 1
    meta_dict: dict[str, AttentionMetadata] = {}
    for group in kv_cfg.kv_cache_groups:
        g_bt = torch.tensor([[next_bid], [next_bid + 1]], dtype=torch.int32, device=dev)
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
            meta_dict.setdefault(attn.prefix, meta_dict[attn.swa_cache_layer.prefix])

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
            meta_dict[cast(DeepseekV41DecoderLayer, lyr).attn.swa_cache_layer.prefix]
            for lyr in dspark.model.layers
        ]
        dspark.precompute_and_store_context_kv(torch.cat(aux, dim=-1), pos, d_metas)

    draft_ids = torch.tensor([4, 7, 6, 7], dtype=torch.int32, device=dev)
    draft_pos = torch.tensor([4, 5, 4, 5], dtype=torch.int32, device=dev)
    draft_meta: dict[str, AttentionMetadata] = {}
    for raw_layer in dspark.model.layers:
        attn = cast(DeepseekV41DecoderLayer, raw_layer).attn
        base_m = meta_dict[attn.swa_cache_layer.prefix]
        dm = AttentionMetadata(
            input_positions=draft_pos,
            block_tables=base_m.block_tables,
            seq_lens=torch.tensor([6, 6], dtype=torch.int32, device=dev),
            query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32, device=dev),
            request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32, device=dev),
            query_start_loc_cpu=(0, 2, 4),
            seq_lens_cpu=(6, 6),
            prompt_lens_cpu=(4, 4),
            replay_starts_cpu=None,
        )
        draft_meta[attn.swa_cache_layer.prefix] = draft_meta[attn.prefix] = dm

    proposer_runner = SimpleNamespace(
        device=dev,
        mesh=None,
        max_num_reqs=4,
        input_batch=SimpleNamespace(num_reqs=2),
        _dp_lockstep_enabled=lambda: False,
        _dp_num_tokens_across_dp=lambda num_tokens: None,
        _dp_step_num_chunks=0,
    )
    proposer = DSparkProposer(runner=proposer_runner, vllm_config=vcfg)
    proposer.draft_model = dspark
    proposer.draft_chunks = [
        SimpleNamespace(
            num_reqs=2,
            start_index=0,
            aux_hidden_states=aux,
            attn_ctx=SimpleNamespace(
                request_distribution=torch.tensor(
                    [0, 0, 2], dtype=torch.int32, device=dev
                )
            ),
        )
    ]
    monkeypatch.setattr(proposer, "_update_draft_kv_cache_from_target", lambda c: None)
    monkeypatch.setattr(
        proposer,
        "_prepare_dflash_inputs",
        lambda chunk, next_tokens_device=None, device_seed=None: (
            draft_ids,
            draft_pos,
            torch.tensor([6, 6], dtype=torch.int32, device=dev),
        ),
    )
    monkeypatch.setattr(
        proposer,
        "_build_draft_attn_metadata",
        lambda chunk, padded_len, seq_lens: draft_meta,
    )

    with (
        torch.compiler.set_stance("force_eager"),
        set_vllm_model_wrapper_context(mesh=cast(Any, None)),
    ):
        vcfg.parallel_config.data_parallel_size = 1
        draft_dp1 = cast(
            list[torch.Tensor],
            proposer.propose(
                sampled_token_ids=[[4], [6]],
                discard_sampled_tokens_req_indices=[],
                num_rejected_tokens_np=np.array([0, 0]),
                scheduler_output=None,
                return_device=True,
            ),
        )[0]
        vcfg.parallel_config.data_parallel_size = 8
        draft_dp8 = cast(
            list[torch.Tensor],
            proposer.propose(
                sampled_token_ids=[[4], [6]],
                discard_sampled_tokens_req_indices=[],
                num_rejected_tokens_np=np.array([0, 0]),
                scheduler_output=None,
                return_device=True,
            ),
        )[0]

    assert draft_dp1.shape == (2, 2)
    assert draft_dp8.shape == (2, 2)
    assert torch.equal(draft_dp1.cpu(), draft_dp8.cpu())
    assert int(draft_dp1.cpu().min()) >= 0
    assert int(draft_dp1.cpu().max()) < hf_cfg.vocab_size
    for raw in runner.kv_cache_raw_tensors:
        assert int((raw[0].cpu() != 0).sum()) == 0
    return out.cpu(), aux[0].cpu(), draft_dp1.cpu(), draft_dp8.cpu()


class _DeviceMarkovHead(nn.Module):
    def __init__(
        self,
        vocab: int,
        draft_vocab: int,
        rank: int,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.markov_w1 = nn.Linear(vocab, rank, bias=False, dtype=dtype)
        self.markov_w2 = nn.Linear(rank, draft_vocab, bias=False, dtype=dtype)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.long(), self.markov_w1.weight.T)

    def bias(self, emb: torch.Tensor, lp: Any) -> torch.Tensor:
        del lp
        return self.markov_w2(emb.to(self.markov_w2.weight.dtype)).float()


def _patch_real_layers_with_device_markov(
    monkeypatch: pytest.MonkeyPatch, *, patch_ops: bool
) -> None:
    tmd._patch_real_cpu_layers(monkeypatch, patch_ops=patch_ops)  # noqa: SLF001 -- bind deterministic toy layer weights
    monkeypatch.setattr(
        dsv41_dspark_mod,
        "DSparkMarkovHead",
        lambda vocab, draft_vocab, rank, **kw: _DeviceMarkovHead(
            vocab, draft_vocab, rank, dtype=torch.bfloat16
        ),
    )


def test_should_compose_register_allocator_4l_model_and_dspark_proposer_cpu(
    cpu_dist_ctx: None,
    stub_dsv41_ops: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del cpu_dist_ctx, stub_dsv41_ops
    assert _check_tpu_platform_blhnc(monkeypatch) == "BLHNC"
    monkeypatch.setattr(
        TpuPlatform,
        "set_additional_forward_context",
        classmethod(lambda cls, *args, **kwargs: {}),
    )
    _patch_real_layers_with_device_markov(monkeypatch, patch_ops=True)
    vcfg = _build_4l_vllm_config(torch.device("cpu"))
    out, aux0, draft_dp1, draft_dp8 = _run_composed_4l_roundtrip(
        vcfg, torch.device("cpu"), monkeypatch
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(aux0).all()
    assert torch.equal(draft_dp1, draft_dp8)


@pytest.mark.tpu_test
def test_should_compose_register_allocator_and_dspark_proposer_tpu7x(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch_tpu  # noqa: F401, PLC0415 -- TPU-only hardware test

    request.getfixturevalue("dist_ctx")
    assert _check_tpu_platform_blhnc(monkeypatch) == "BLHNC"
    _patch_real_layers_with_device_markov(monkeypatch, patch_ops=False)

    with monkeypatch.context() as mp:
        mp.setattr(current_platform, "device_name", "cpu")
        mp.setattr(current_platform, "device_type", "cpu")
        _patch_real_layers_with_device_markov(mp, patch_ops=True)
        tmd._install_stub_dsv41_ops(mp)  # noqa: SLF001 -- reuse single-bank PyTorch stub ops for CPU reference
        vcfg_cpu = _build_4l_vllm_config(torch.device("cpu"))
        out_cpu, aux_cpu, draft_dp1_cpu, _ = _run_composed_4l_roundtrip(
            vcfg_cpu, torch.device("cpu"), mp
        )

    vcfg_tpu = _build_4l_vllm_config(torch.device("tpu:0"))
    out_tpu, aux_tpu, draft_dp1_tpu, draft_dp8_tpu = _run_composed_4l_roundtrip(
        vcfg_tpu, torch.device("tpu:0"), monkeypatch
    )
    for got, ref in ((out_tpu, out_cpu), (aux_tpu, aux_cpu)):
        assert torch.isfinite(got).all() and torch.isfinite(ref).all()
        cos = torch.nn.functional.cosine_similarity(
            got.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.998, f"TPU7x vs CPU cosine similarity {cos:.6f}"
        torch.testing.assert_close(got, ref, rtol=1.5e-1, atol=2.0e-1)
    assert torch.equal(draft_dp1_tpu, draft_dp8_tpu)
    assert draft_dp1_tpu.shape == draft_dp1_cpu.shape
