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
"""Verification tests for DeepSeek-V4.1-Flash TPU7x serving and eval recipes."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
BENCH_DIR = REPO_ROOT / "scripts" / "vllm" / "benchmarking"
CONFIGS_DIR = BENCH_DIR / "configs"
GSM8K_BASELINE = (
    BENCH_DIR / "baselines" / "eval" / "deepseek-v41-flash-dp8-ep.gsm8k.baseline.json"
)
RECIPES_DOC = REPO_ROOT / "docs" / "deployment" / "v7x_recipes.md"
RECIPE_SCRIPTS = (
    "deepseek-v41-flash-dp8-ep.sh",
    "deepseek-v41-flash-dp8-ep-128k-prefill.sh",
    "deepseek-v41-flash-dp8-ep-dspark-decode.sh",
)
SC_OFFLOAD_FLAG = "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes"
HARNESS_PRE_SOURCE_DEFAULTS = {
    "ISL_OSL_CONFIGS": "512:512",
    "CONCURRENCY_OPTIONS": "1",
    "NUM_PROMPTS": "",
    "BENCHMARK_WARMUP_RUNS": "0",
    "LM_EVAL_TASKS": "mmlu_llama mmlu_pro",
    "EVAL_TOLERANCE": "",
}
_TWO_BANK_FORBIDDEN_RE = re.compile(
    r"\b(?:2-bank|two-bank|" + "sub_block_" + "striped|" + "NUM_CACHE_" + r"BANKS)\b",
    re.IGNORECASE,
)


def _source_config(
    script_name: str,
    *keys: str,
    pre_env: dict[str, str] | None = None,
    source_count: int = 1,
) -> dict[str, str]:
    script_path = CONFIGS_DIR / script_name
    assert script_path.is_file(), f"Missing config script: {script_path}"
    printf_lines = " ".join(f'"{k}=${{{k}:-}}"' for k in keys)
    unset_vars = (
        'unset "${!DEEPSEEK_V41_@}" LIBTPU_INIT_ARGS EXTRA_SERVE_ARGS MODEL_URI '
        "KV_CACHE_MEMORY_BYTES COMPILE_SIZES MAX_NUM_SEQS MAX_MODEL_LEN "
        "MOE_REQUANTIZE_BLOCK_SIZE; "
    )
    exports = "".join(
        f"export {k}={shlex.quote(v)}; " for k, v in (pre_env or {}).items()
    )
    sources = " && ".join(f'source "{script_path}"' for _ in range(source_count))
    cmd = f'{unset_vars}{exports}{sources} && printf "%s\\n" {printf_lines}'
    res = subprocess.run(
        ["bash", "-e", "-c", cmd],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ,
    )
    out: dict[str, str] = {}
    for line in res.stdout.splitlines():
        k, _, v = line.partition("=")
        out[k] = v
    return out


def _module_to_path(module_name: str) -> Path | None:
    rel = SRC_ROOT.joinpath(*module_name.split("."))
    init_file = rel / "__init__.py"
    if init_file.is_file():
        return init_file
    py_file = rel.with_suffix(".py")
    if py_file.is_file():
        return py_file
    return None


def _iter_eager_import_nodes(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    nodes: list[ast.Import | ast.ImportFrom] = []

    def _collect(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                nodes.append(stmt)
            elif isinstance(stmt, ast.If):
                _collect(stmt.body)
                _collect(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _collect(stmt.body)
                _collect(stmt.orelse)
                _collect(stmt.finalbody)
                for handler in stmt.handlers:
                    _collect(handler.body)

    _collect(tree.body)
    return nodes


def test_should_pass_bash_syntax_check_and_hygiene_for_all_recipes() -> None:
    for script_name in RECIPE_SCRIPTS:
        script_path = CONFIGS_DIR / script_name
        assert script_path.is_file(), f"Missing config script: {script_path}"
        syntax = subprocess.run(
            ["bash", "-n", str(script_path)],
            capture_output=True,
            text=True,
        )
        assert syntax.returncode == 0, syntax.stderr
        content = script_path.read_text(encoding="utf-8")
        assert "_caller_env" not in content
        assert "/proc/" not in content
        assert "TPU_PREMAPPED_BUFFER_SIZE" not in content
        assert _TWO_BANK_FORBIDDEN_RE.search(content) is None
        default_env = _source_config(
            script_name,
            "MOE_REQUANTIZE_BLOCK_SIZE",
            pre_env={"MOE_REQUANTIZE_BLOCK_SIZE": ""},
        )
        assert default_env["MOE_REQUANTIZE_BLOCK_SIZE"] == "256"
        overridden = _source_config(
            script_name,
            "MOE_REQUANTIZE_BLOCK_SIZE",
            pre_env={"MOE_REQUANTIZE_BLOCK_SIZE": "128"},
        )
        assert overridden["MOE_REQUANTIZE_BLOCK_SIZE"] == "128"


def test_should_apply_defaults_and_overrides_for_dp8_ep_recipe() -> None:
    env = _source_config(
        "deepseek-v41-flash-dp8-ep.sh",
        "MODEL",
        "TENSOR_PARALLELISM",
        "DATA_PARALLELISM",
        "ENABLE_EP",
        "ENABLE_PREFIX_CACHING",
        "MAX_MODEL_LEN",
        "MAX_NUM_SEQS",
        "KV_CACHE_MEMORY_BYTES",
        "COMPILE_SIZES",
        "NUM_PROMPTS",
        "ISL_OSL_CONFIGS",
        "CONCURRENCY_OPTIONS",
        "BENCHMARK_WARMUP_RUNS",
        "LM_EVAL_TASKS",
        "EVAL_TOLERANCE",
        "EXTRA_SERVE_ARGS",
        pre_env=HARNESS_PRE_SOURCE_DEFAULTS,
    )
    assert env["MODEL"] == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert env["TENSOR_PARALLELISM"] == "1"
    assert env["DATA_PARALLELISM"] == "8"
    assert env["ENABLE_EP"] == "true"
    assert env["ENABLE_PREFIX_CACHING"] == "true"
    assert env["MAX_MODEL_LEN"] == "8192"
    assert env["MAX_NUM_SEQS"] == "16"
    assert env["KV_CACHE_MEMORY_BYTES"] == "4294967296"
    assert env["COMPILE_SIZES"] == "[8,64,2048]"
    assert env["NUM_PROMPTS"] == "16"
    assert env["ISL_OSL_CONFIGS"] == "128:16 4096:1024"
    assert env["CONCURRENCY_OPTIONS"] == "8"
    assert env["BENCHMARK_WARMUP_RUNS"] == "1"
    assert env["LM_EVAL_TASKS"] == "gsm8k"
    assert env["EVAL_TOLERANCE"] == "0.03"
    assert "--block-size=16" in env["EXTRA_SERVE_ARGS"]
    assert "--enable-ep-weight-filter" in env["EXTRA_SERVE_ARGS"]
    assert "--safetensors-load-strategy=prefetch" in env["EXTRA_SERVE_ARGS"]
    assert "--safetensors-prefetch-num-threads=8" in env["EXTRA_SERVE_ARGS"]

    override = _source_config(
        "deepseek-v41-flash-dp8-ep.sh",
        "MODEL",
        "KV_CACHE_MEMORY_BYTES",
        "COMPILE_SIZES",
        "MAX_NUM_SEQS",
        "NUM_PROMPTS",
        "ISL_OSL_CONFIGS",
        "CONCURRENCY_OPTIONS",
        "BENCHMARK_WARMUP_RUNS",
        "LM_EVAL_TASKS",
        "EVAL_TOLERANCE",
        "EXTRA_SERVE_ARGS",
        pre_env={
            **HARNESS_PRE_SOURCE_DEFAULTS,
            "DEEPSEEK_V41_MODEL": "custom/dsv41",
            "KV_CACHE_MEMORY_BYTES": "21474836480",
            "COMPILE_SIZES": "[64,288,2048]",
            "MAX_NUM_SEQS": "48",
            "EXTRA_SERVE_ARGS": "--max-log-len=64",
            "DEEPSEEK_V41_NUM_PROMPTS": "32",
            "DEEPSEEK_V41_ISL_OSL_CONFIGS": "4096:1024",
            "DEEPSEEK_V41_CONCURRENCY_OPTIONS": "16",
            "DEEPSEEK_V41_BENCHMARK_WARMUP_RUNS": "2",
            "DEEPSEEK_V41_LM_EVAL_TASKS": "gsm8k_cot",
            "DEEPSEEK_V41_EVAL_TOLERANCE": "0.02",
        },
    )
    assert override["MODEL"] == "custom/dsv41"
    assert override["KV_CACHE_MEMORY_BYTES"] == "21474836480"
    assert override["COMPILE_SIZES"] == "[64,288,2048]"
    assert override["MAX_NUM_SEQS"] == "48"
    assert override["NUM_PROMPTS"] == "32"
    assert override["ISL_OSL_CONFIGS"] == "4096:1024"
    assert override["CONCURRENCY_OPTIONS"] == "16"
    assert override["BENCHMARK_WARMUP_RUNS"] == "2"
    assert override["LM_EVAL_TASKS"] == "gsm8k_cot"
    assert override["EVAL_TOLERANCE"] == "0.02"
    assert override["EXTRA_SERVE_ARGS"].startswith("--max-log-len=64 ")
    assert "--kv-cache-memory-bytes=21474836480" in override["EXTRA_SERVE_ARGS"]


def test_should_apply_defaults_and_overrides_for_128k_and_dspark_recipes() -> None:
    prefill = _source_config(
        "deepseek-v41-flash-dp8-ep-128k-prefill.sh",
        "ENABLE_PREFIX_CACHING",
        "MAX_MODEL_LEN",
        "KV_CACHE_MEMORY_BYTES",
        "COMPILE_SIZES",
        "NUM_PROMPTS",
        "ISL_OSL_CONFIGS",
        "CONCURRENCY_OPTIONS",
        "BENCHMARK_WARMUP_RUNS",
        "EXTRA_SERVE_ARGS",
        pre_env=HARNESS_PRE_SOURCE_DEFAULTS,
    )
    assert prefill["ENABLE_PREFIX_CACHING"] == "false"
    assert prefill["MAX_MODEL_LEN"] == "131072"
    assert prefill["KV_CACHE_MEMORY_BYTES"] == "21474836480"
    assert prefill["COMPILE_SIZES"] == "[2,2048]"
    assert prefill["NUM_PROMPTS"] == "8"
    assert prefill["ISL_OSL_CONFIGS"] == "129024:1"
    assert prefill["CONCURRENCY_OPTIONS"] == "1"
    assert prefill["BENCHMARK_WARMUP_RUNS"] == "1"
    assert "--block-size=16" in prefill["EXTRA_SERVE_ARGS"]

    decode = _source_config(
        "deepseek-v41-flash-dp8-ep-dspark-decode.sh",
        "ENABLE_PREFIX_CACHING",
        "MAX_MODEL_LEN",
        "MAX_NUM_SEQS",
        "KV_CACHE_MEMORY_BYTES",
        "NUM_PROMPTS",
        "ISL_OSL_CONFIGS",
        "CONCURRENCY_OPTIONS",
        "BENCHMARK_WARMUP_RUNS",
        "EXTRA_SERVE_ARGS",
        pre_env=HARNESS_PRE_SOURCE_DEFAULTS,
    )
    assert decode["ENABLE_PREFIX_CACHING"] == "true"
    assert decode["MAX_MODEL_LEN"] == "131072"
    assert decode["MAX_NUM_SEQS"] == "48"
    assert decode["KV_CACHE_MEMORY_BYTES"] == "21474836480"
    assert decode["NUM_PROMPTS"] == ""
    assert decode["ISL_OSL_CONFIGS"] == "129024:2048"
    assert decode["CONCURRENCY_OPTIONS"] == "64"
    assert decode["BENCHMARK_WARMUP_RUNS"] == "1"
    assert '"method":"dspark"' in decode["EXTRA_SERVE_ARGS"]
    assert '"num_speculative_tokens":5' in decode["EXTRA_SERVE_ARGS"]
    assert "--enable-ep-weight-filter" in decode["EXTRA_SERVE_ARGS"]
    assert "--safetensors-load-strategy=prefetch" in decode["EXTRA_SERVE_ARGS"]
    assert "--safetensors-prefetch-num-threads=8" in decode["EXTRA_SERVE_ARGS"]
    assert "--safetensors-load-strategy=lazy" not in decode["EXTRA_SERVE_ARGS"]

    decode_override = _source_config(
        "deepseek-v41-flash-dp8-ep-dspark-decode.sh",
        "NUM_PROMPTS",
        "ISL_OSL_CONFIGS",
        "CONCURRENCY_OPTIONS",
        "BENCHMARK_WARMUP_RUNS",
        "EXTRA_SERVE_ARGS",
        pre_env={
            **HARNESS_PRE_SOURCE_DEFAULTS,
            "MODEL_URI": "gs://example-bucket/dsv41",
            "DEEPSEEK_V41_NUM_PROMPTS": "128",
            "DEEPSEEK_V41_ISL_OSL_CONFIGS": "65536:1024",
            "DEEPSEEK_V41_CONCURRENCY_OPTIONS": "32",
            "DEEPSEEK_V41_BENCHMARK_WARMUP_RUNS": "2",
        },
    )
    assert decode_override["NUM_PROMPTS"] == "128"
    assert decode_override["ISL_OSL_CONFIGS"] == "65536:1024"
    assert decode_override["CONCURRENCY_OPTIONS"] == "32"
    assert decode_override["BENCHMARK_WARMUP_RUNS"] == "2"
    assert '"model":"gs://example-bucket/dsv41"' in decode_override["EXTRA_SERVE_ARGS"]


@pytest.mark.parametrize("script_name", RECIPE_SCRIPTS)
def test_should_keep_libtpu_init_args_idempotent(script_name: str) -> None:
    fresh = _source_config(script_name, "LIBTPU_INIT_ARGS")
    assert fresh["LIBTPU_INIT_ARGS"] == f"{SC_OFFLOAD_FLAG}=0"

    re_sourced = _source_config(script_name, "LIBTPU_INIT_ARGS", source_count=2)
    assert re_sourced["LIBTPU_INIT_ARGS"].count(SC_OFFLOAD_FLAG) == 1

    preserved = _source_config(
        script_name,
        "LIBTPU_INIT_ARGS",
        pre_env={"LIBTPU_INIT_ARGS": f"--other=1 {SC_OFFLOAD_FLAG}=262144"},
    )
    assert preserved["LIBTPU_INIT_ARGS"] == f"--other=1 {SC_OFFLOAD_FLAG}=262144"


def test_should_validate_gsm8k_baseline_and_regression_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert GSM8K_BASELINE.is_file()
    baseline = json.loads(GSM8K_BASELINE.read_text(encoding="utf-8"))
    score = baseline["gsm8k"]["exact_match,flexible-extract"]
    stderr = baseline["gsm8k"]["exact_match_stderr,flexible-extract"]
    assert score >= 0.96
    assert stderr > 0.0
    assert baseline["gsm8k"]["limit"] == 100
    assert baseline["gsm8k"]["num_fewshot"] == 5

    spec = importlib.util.spec_from_file_location(
        "check_regression", BENCH_DIR / "check_regression.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_regression", mod)
    spec.loader.exec_module(mod)

    passing = mod.check_eval(
        {
            "gsm8k": {
                "exact_match,flexible-extract": score,
                "exact_match_stderr,flexible-extract": stderr,
            }
        },
        baseline,
        tolerance=0.03,
    )
    assert passing.failed_count == 0

    regressed = mod.check_eval(
        {
            "gsm8k": {
                "exact_match,flexible-extract": score - 0.10,
                "exact_match_stderr,flexible-extract": stderr,
            }
        },
        baseline,
        tolerance=0.03,
    )
    assert regressed.failed_count > 0


def test_should_document_single_bank_recipes_and_limits_in_v7x_recipes() -> None:
    doc = RECIPES_DOC.read_text(encoding="utf-8")
    assert "deepseek-ai/DeepSeek-V4-Flash" in doc
    assert "deepseek-ai/DeepSeek-V4-Pro-0813" in doc
    assert "deepseek-ai/DeepSeek-V4.1-Flash" in doc
    for cfg in RECIPE_SCRIPTS:
        assert cfg in doc
    assert "deepseek-v41-flash-dp8-ep.gsm8k.baseline.json" in doc
    assert "29,959" in doc
    assert "Nightly Smoke" not in doc
    limit_lines = [
        line for line in doc.splitlines() if "KV_CACHE_MEMORY_BYTES <= 70.0 GiB" in line
    ]
    assert len(limit_lines) == 1
    assert "524,288" in limit_lines[0]
    assert "143,360" in limit_lines[0]
    assert "16.000 GiB" in limit_lines[0]
    assert "--enable-ep-weight-filter" in doc
    assert "--safetensors-load-strategy=prefetch" in doc
    assert "MOE_REQUANTIZE_BLOCK_SIZE=256" in doc
    assert _TWO_BANK_FORBIDDEN_RE.search(doc) is None


def test_should_keep_deepseek_v41_lazy_from_runner_and_registry_imports() -> None:
    init_path = SRC_ROOT / "vllm_torchtpu" / "models" / "vllm" / "__init__.py"
    init_src = init_path.read_text(encoding="utf-8")
    assert (
        '"vllm_torchtpu.models.vllm.deepseek_v41.model:DeepseekV41ForCausalLM"'
        in init_src
    )
    assert (
        '"vllm_torchtpu.models.vllm.deepseek_v41.dspark:DSparkDeepseekV41ForCausalLM"'
        in init_src
    )

    visited: set[str] = set()
    queue = [
        "vllm_torchtpu.runner.kv_cache_manager",
        "vllm_torchtpu.runner.tpu_runner",
        "vllm_torchtpu.models.vllm",
    ]
    while queue:
        mod = queue.pop()
        if mod in visited:
            continue
        visited.add(mod)
        assert "deepseek_v41" not in mod, f"Eager deepseek_v41 import via {mod}"
        mod_path = _module_to_path(mod)
        if mod_path is None:
            continue
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        pkg = mod if mod_path.name == "__init__.py" else mod.rpartition(".")[0]
        for node in _iter_eager_import_nodes(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("vllm_torchtpu"):
                        queue.append(alias.name)
            else:
                base = node.module or ""
                if node.level > 0:
                    parts = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
                    full = ".".join(parts + ([base] if base else []))
                else:
                    full = base
                if full.startswith("vllm_torchtpu"):
                    queue.append(full)
                    for alias in node.names:
                        queue.append(f"{full}.{alias.name}")


def test_should_have_zero_legacy_v4_coupling_across_deepseek_v41_stack() -> None:
    legacy_pkg = "deepseek_" + "v4"
    src_pattern = re.compile(rf"\b{legacy_pkg}\b")
    test_pattern = re.compile(rf"vllm_torchtpu\..*{legacy_pkg}\b")

    for py_path in sorted((SRC_ROOT / "vllm_torchtpu").rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        if "deepseek_v41" not in rel:
            continue
        text = py_path.read_text(encoding="utf-8")
        assert src_pattern.search(text) is None, f"Unexpected {legacy_pkg} ref in {rel}"

    for py_path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        if "deepseek_v41" not in rel:
            continue
        text = py_path.read_text(encoding="utf-8")
        assert test_pattern.search(text) is None, (
            f"Unexpected torchtpu {legacy_pkg} ref in {rel}"
        )
