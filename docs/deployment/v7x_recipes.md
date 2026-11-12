# TPU v7x (Ironwood) Serving Recipes

**TPU v7x (Ironwood)** is Google Cloud's 7th-generation TPU architecture. Each physical TPU v7x chip exposes **2 logical TensorCore devices** to PyTorch and JAX (`192 GB` HBM per chip / `96 GB` per logical device), so a single 4-chip TPU v7x host (`tpu7x-8`) provides **8 logical TPU devices** and `768 GB` of total HBM.

The recipes below are extracted directly from the repository's active PR and nightly CI performance benchmark configurations in [`scripts/vllm/benchmarking/configs/`](https://github.com/vllm-project/vllm-torchtpu/tree/main/scripts/vllm/benchmarking/configs) (scheduled via [`.buildkite/pipeline_perf.yml`](https://github.com/vllm-project/vllm-torchtpu/blob/main/.buildkite/pipeline_perf.yml)).

---

## Summary of Validated TPU v7x Topologies

| Model Checkpoint | Slice / Devices | Parallelism Layout | Quantization & KV Cache | CI Benchmark Config |
| :--- | :--- | :--- | :--- | :--- |
| `deepseek-ai/DeepSeek-V4.1-Flash` | `v7x-8` (1 host, 8 devices) | `TP=1, DP=8` + EP | FP8 weights (W4A8 MoE), `fp8` KV | [`deepseek-v41-flash-dp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v41-flash-dp8-ep.sh), [`deepseek-v41-flash-dp8-ep-128k-prefill.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v41-flash-dp8-ep-128k-prefill.sh), [`deepseek-v41-flash-dp8-ep-dspark-decode.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v41-flash-dp8-ep-dspark-decode.sh) |
| `Qwen/Qwen3.5-397B-A17B-FP8` | `v7x-8` (1 host, 8 devices) | `TP=1, DP=8` + EP | `fp8` weights, `fp8` KV | [`qwen3.5-397b-fp8-tp1-dp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp1-dp8-ep.sh) |
| `Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8` | `v7x-8` (1 host, 8 devices) | `TP=8, DP=1` + EP | `fp8` weights, `fp8` KV | [`qwen3-coder-480b-fp8-tp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/qwen3-coder-480b-fp8-tp8-ep.sh) |
| `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` | `v7x-8` (1 host, 8 devices) | `TP=8, DP=1` + EP | `fp8` weights, `fp8` KV | [`qwen3-coder-30b-fp8-tp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/qwen3-coder-30b-fp8-tp8-ep.sh) |
| `Qwen/Qwen3.5-35B-A3B-FP8` | `v7x-8` (1 host, 8 devices) | `TP=8, DP=1` + EP | `fp8` weights, `fp8` KV | [`qwen3.5-35b-fp8-tp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/qwen3.5-35b-fp8-tp8-ep.sh) |
| `RedHatAI/gemma-4-31B-it-FP8-Dynamic` | `v7x-8` (1 host, 8 devices) | `TP=2, DP=4` | `compressed-tensors` FP8 | [`gemma-4-31b-fp8-dp4-tp2-multimodal.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/gemma-4-31b-fp8-dp4-tp2-multimodal.sh) |
| `deepseek-ai/DeepSeek-V4-Flash` | `v7x-8` (1 host, 8 devices) | `TP=1, DP=8` + EP | `deepseek_v4_fp8` (W4A8 MoE), `fp8_e4m3` KV | [`deepseek-v4-flash-dp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v4-flash-dp8-ep.sh) |
| `zai-org/GLM-5.2-FP8` | `v7x-16` (2 hosts, 16 devices) | `TP=1, DP=16` + EP | `fp8` weights, `fp8` KV | [`glm-5.2-fp8-dp16-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/glm-5.2-fp8-dp16-ep.sh) |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | `v7x-16` (2 hosts, 16 devices) | `TP=1, DP=16` + EP | `deepseek_v4_fp8` (W4A8 MoE), `fp8_e4m3` KV | [`deepseek-v4-pro-dp16-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v4-pro-dp16-ep.sh) |
| `moonshotai/Kimi-K3` | `v7x-32` (4 hosts, 32 devices) | `TP=32, DP=1` + EP | `compressed-tensors` FP8, `fp8` KV | [`kimi-k3-tp32-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/kimi-k3-tp32-ep.sh) |

---

## 1. Single-Host Recipes (`v7x-8` — 8 Logical Devices)

### `deepseek-ai/DeepSeek-V4.1-Flash` (`TP=1, DP=8 + EP`)

Single-host recipes on `TPU v7x-8` using single-bank contiguous `BLHNC` KV pools (`8` root pools with `[64, 64, 32, 64, 16, 16, 16, 8]` rows/block = `143,360` bytes/block across all `51` target / `54` target+draft owned cache layers, `1.0000x` budget parity):

- [`deepseek-v41-flash-dp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v41-flash-dp8-ep.sh): Mixed serving and `lm_eval` 5-shot `GSM8K` accuracy gate (`--enable-ep-weight-filter`, `--safetensors-load-strategy=prefetch`, `--block-size=16`, `ENABLE_PREFIX_CACHING=true`, `EVAL_TOLERANCE=0.03`, `MAX_MODEL_LEN=8192`, `KV_CACHE_MEMORY_BYTES=4294967296` = `4 GiB` / `29,959` blocks per rank, `COMPILE_SIZES=[8,64,2048]`). Measured on `TPU v7x-8` (`temperature=0`, `0` failed requests):
  - **5-shot `GSM8K` (`limit=100`, `max_gen_toks=1024`, baseline at [`deepseek-v41-flash-dp8-ep.gsm8k.baseline.json`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/baselines/eval/deepseek-v41-flash-dp8-ep.gsm8k.baseline.json))**: `0.98 ± 0.0141` `flexible-extract` (`0.94 ± 0.0239` `strict-match`).
  - **Smoke (`ISL=128, OSL=16, Concurrency=8`, `num_prompts=16`, `warmup=1`)**: `668.51 tok/s` total throughput, `74.28 tok/s` output throughput, `24.71 ms` median TPOT (`35.23 ms` mean), `1346.94 ms` median TTFT.
  - **Mixed serving (`ISL=4096, OSL=1024, Concurrency=8`, `num_prompts=16`, `warmup=1`)**: `1246.23 tok/s` total throughput, `249.25 tok/s` output throughput, `25.63 ms` median TPOT (`27.87 ms` mean), `5543.27 ms` median TTFT.
  - **High-concurrency decode (`ISL=8000, OSL=6000, Concurrency=384`, `MAX_MODEL_LEN=131072`, `MAX_NUM_SEQS=48`, `KV_CACHE_MEMORY_BYTES=21474836480` = `149,796` blocks, `COMPILE_SIZES=[64,288,2048]`)**: `7248.0 tok/s` peak 1s / `6793.60 tok/s` peak 10s / `6641.50 tok/s` full-overlap output throughput (`57.07 ms` full-overlap median ITL over `335.92 s`); end-to-end `8455.07 tok/s` total, `3623.60 tok/s` output, `81.41 ms` median TPOT, `57.19 ms` median ITL, `63.98 s` median TTFT.
  - **High-memory single-bank allocation (up to `70.0 GiB` per rank)**: Physical `TPU v7x` allocator verified at `64.000 GiB` (`479,349` blocks, `L20 NoPE = 14.629 GiB <= 16.000 GiB`) and `70.000 GiB` (`524,288` blocks, `L20 NoPE = 16.000 GiB`), failing fast at `524,289` blocks (`ValueError`); live `vllm serve` verified at `KV_CACHE_MEMORY_BYTES=51539607552` (`48.000 GiB`, `359,511` blocks per rank across all `8` ranks, `8/8` requests served at `ISL=128, OSL=16, Concurrency=8`).
- [`deepseek-v41-flash-dp8-ep-128k-prefill.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v41-flash-dp8-ep-128k-prefill.sh): Manual `128k` pure prefill benchmark (`ISL=129024, OSL=1`, `MAX_MODEL_LEN=131072`, `KV_CACHE_MEMORY_BYTES=21474836480` = `20 GiB` / `149,796` blocks, `ENABLE_PREFIX_CACHING=false`, `num_prompts=8`, `warmup=1`, `temperature=0`, `0` failed). Measured on `TPU v7x-8`:
  - **`Concurrency=1`**: `4653.31 tok/s` total throughput, `27726.42 ms` mean / `27767.89 ms` median / `27803.17 ms` P99 TTFT.
  - **`DEEPSEEK_V41_CONCURRENCY_OPTIONS=8`**: `32142.24 tok/s` total throughput, `30010.50 ms` mean / `29840.29 ms` median / `32090.17 ms` P99 TTFT.
- [`deepseek-v41-flash-dp8-ep-dspark-decode.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v41-flash-dp8-ep-dspark-decode.sh): Manual `DSpark K=5` speculative decode recipe (script defaults: `ISL=129024, OSL=2048, Concurrency=64`, `NUM_PROMPTS=""` so `run_benchmarks.sh` falls back to its default `${NUM_PROMPTS:-320}` (`320` prompts), `MAX_MODEL_LEN=131072`, `MAX_NUM_SEQS=48`, `KV_CACHE_MEMORY_BYTES=21474836480` = `149,796` blocks across `54` owned cache layers, `COMPILE_SIZES=[64,288,2048]`, `--enable-ep-weight-filter`, `--safetensors-load-strategy=prefetch`, `--safetensors-prefetch-num-threads=8`). Measured on `TPU v7x-8` (`MAX_NUM_SEQS=8`, `COMPILE_SIZES=[64,2048]`, `temperature=0`, `0` failed):
  - **Periodic steady-state (`ISL=8000, OSL=1024, Concurrency=8`)**: `100.00%` acceptance (`13,680/13,680` draft tokens across `2,736` draft steps over warmup and timed waves, `6.000` mean acceptance length), `1049.40 tok/s` steady-state output throughput (`794.68 tok/s` end-to-end including `2.51 s` median TTFT), `7.62 ms` median / `7.70 ms` mean TPOT (`7.75 s` decode span).
  - **Random decode (`ISL=8000, OSL=1024, Concurrency=8`, `num_prompts=16`)**: `69.13%` acceptance (`12,723/18,405` draft tokens across `3,681` draft steps, `4.456` mean acceptance length), `1890.08 tok/s` total / `214.48 tok/s` output throughput, `17.97 ms` median / `19.37 ms` mean TPOT, `14.33 s` median TTFT.
  - **Single-request smoke (`ISL=256, OSL=18, Concurrency=1`, `num_prompts=4`, `warmup=1`)**: `199.42 tok/s` total / `13.10 tok/s` output, `24.12 ms` median TPOT, `18.92%` timed acceptance (`35/185` draft tokens across `37` drafts, `1.946` mean acceptance length).
  - **5-shot `GSM8K` (`limit=100`, `max_gen_toks=1024`)**: `0.99 ± 0.0100` `flexible-extract` (`0.94 ± 0.0239` `strict-match`), `53.51%` acceptance (`7,002/13,085` draft tokens across `2,617` draft steps, `3.676` mean acceptance length, per-position `[0.8143, 0.6718, 0.5227, 0.3985, 0.2682]`).

```bash
export OMP_NUM_THREADS=1
export NEW_MODEL_DESIGN=1
export MODEL_IMPL_TYPE=vllm
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_USE_AOT_COMPILE=0
export USE_MOE_FUSED_EP_KERNEL=1
export MOE_FUSED_EP_ENABLE_W4A8=1
export MOE_FUSED_EP_V2_SHARDED_PLAN=1
export MOE_REQUANTIZE_BLOCK_SIZE=256
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+${LIBTPU_INIT_ARGS} }--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0"

vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --api-server-count 1 \
  --enable-ep-weight-filter \
  --safetensors-load-strategy=prefetch \
  --safetensors-prefetch-num-threads 8 \
  --kv-cache-dtype fp8 \
  --attention-backend CUSTOM \
  --max-model-len 8192 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.85 \
  --block-size 16 \
  --kv-cache-memory-bytes 4294967296 \
  --compilation-config '{"compile_sizes":[8,64,2048]}' \
  --async-scheduling \
  --enable-prefix-caching \
  --port 8000
```

> [!NOTE]
> **Verification, Manual Commands & Limitations**:
>
> - **Smoke + GSM8K Accuracy Gate**: `./scripts/vllm/benchmarking/run_eval_flow.sh --config deepseek-v41-flash-dp8-ep --run-lm-eval`
> - **128k Pure Prefill (Manual Only)**: `./scripts/vllm/benchmarking/run_benchmarks.sh --config deepseek-v41-flash-dp8-ep-128k-prefill`
> - **DSpark Decode Benchmark (Manual Only)**: `./scripts/vllm/benchmarking/run_benchmarks.sh --config deepseek-v41-flash-dp8-ep-dspark-decode`
> - **Mixed Serving (Manual Only)**: `DEEPSEEK_V41_ISL_OSL_CONFIGS=4096:1024 DEEPSEEK_V41_CONCURRENCY_OPTIONS=8 ./scripts/vllm/benchmarking/run_benchmarks.sh --config deepseek-v41-flash-dp8-ep` (the `DEEPSEEK_V41_*` prefix overrides `run_benchmarks.sh` pre-source harness defaults for `ISL_OSL_CONFIGS`, `CONCURRENCY_OPTIONS`, `NUM_PROMPTS`, `BENCHMARK_WARMUP_RUNS`, and `LM_EVAL_TASKS`).
> - **Limitations**:
>   - Single-bank contiguous KV pools enforce a user-facing per-rank ceiling of `KV_CACHE_MEMORY_BYTES <= 70.0 GiB` (`524,288` blocks at `143,360` bytes/block), bounded by the `16.000 GiB` SparseCore single-tensor limit on the `64`-row `L20` NoPE pool; on a `96 GB` logical `v7x` device after model weights and XLA runtime buffers, live `vllm serve` fits up to `48.0 GiB` per rank (`359,511` blocks).
>   - High-concurrency (`Concurrency=384`) `DSpark` speculative vs. non-speculative serving throughput comparison remains open.
>   - External Raiden daemon KV transfer throughput benchmarking remains pending a mounted Raiden cluster.

### `Qwen/Qwen3.5-397B-A17B-FP8` (`TP=1, DP=8 + EP`)

Golden throughput recipe on a single TPU v7x host ([`scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp1-dp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp1-dp8-ep.sh)):

```bash
export USE_MOE_SPARSE_CORE=1
export ONEHOT_MOE_PERMUTE_THRESHOLD=32768

vllm serve Qwen/Qwen3.5-397B-A17B-FP8 \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --attention-backend CUSTOM \
  --max-model-len 10240 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.92 \
  --block-size 256 \
  --async-scheduling \
  --no-enable-prefix-caching \
  --language-model-only \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --port 8000
```

> [!TIP]
> **Alternative Parallelism Layouts for `Qwen3.5-397B-A17B-FP8`**: For lower per-request latency at smaller concurrencies, use `--tensor-parallel-size 2 --data-parallel-size 4` ([`qwen3.5-397b-fp8-tp2-dp4-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp2-dp4-ep.sh)) or `--tensor-parallel-size 8 --data-parallel-size 1` ([`qwen3.5-397b-fp8-tp8-dp1-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/qwen3.5-397b-fp8-tp8-dp1-ep.sh)).

### `Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8` (`TP=8 + EP`)

Validated nightly in [`scripts/vllm/benchmarking/configs/qwen3-coder-480b-fp8-tp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/qwen3-coder-480b-fp8-tp8-ep.sh):

```bash
vllm serve Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8 \
  --tensor-parallel-size 8 \
  --data-parallel-size 1 \
  --enable-expert-parallel \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --attention-backend CUSTOM \
  --max-model-len 16384 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 512 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --no-enable-prefix-caching \
  --port 8000
```

### `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` (`TP=8 + EP`)

Used as the PR-time performance guard gate ([`scripts/vllm/benchmarking/configs/qwen3-coder-30b-fp8-tp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/qwen3-coder-30b-fp8-tp8-ep.sh)):

```bash
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --attention-backend CUSTOM \
  --max-model-len 16384 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 512 \
  --gpu-memory-utilization 0.95 \
  --async-scheduling \
  --no-enable-prefix-caching \
  --port 8000
```

### `deepseek-ai/DeepSeek-V4-Flash` (`TP=1, DP=8 + EP`)

Validated nightly on a single TPU v7x host (`v7x-8`) with W4A8 load-time MoE requantization ([`scripts/vllm/benchmarking/configs/deepseek-v4-flash-dp8-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v4-flash-dp8-ep.sh)):

**Server:**

```bash
export MOE_REQUANTIZE_WEIGHT_DTYPE=fp4
export MOE_REQUANTIZE_BLOCK_SIZE=512
export TPU_ROPE_CACHE_ROW_MAJOR=1
export TPU_MOE_HASH_TABLE_ROW_MAJOR=1

vllm serve deepseek-ai/DeepSeek-V4-Flash \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --quantization deepseek_v4_fp8 \
  --kv-cache-dtype fp8_e4m3 \
  --trust-remote-code \
  --max-model-len 9216 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 256 \
  --no-enable-prefix-caching \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --generation-config="vllm" \
  --override-generation-config='{"do_sample": false, "temperature": 0.0, "model": "deepseek-ai/DeepSeek-V4-Flash"}' \
  --port 8000
```

**Benchmark Client (`8k` input / `1k` output):**

```bash
vllm bench serve \
  --backend vllm \
  --model deepseek-ai/DeepSeek-V4-Flash \
  --dataset-name random \
  --random-input-len 8192 \
  --random-output-len 1024 \
  --num-prompts 2048 \
  --ignore-eos \
  --skip-chat-template
```

---

## 2. Multi-Host Recipes (`v7x-16` & `v7x-32`)

On multi-host TPU v7x slices without large local disks, stream checkpoints directly from Google Cloud Storage (`gs://`) using `--load-format runai_streamer` and `--enable-ep-weight-filter` so each rank downloads only its own MoE expert shard.

### `deepseek-ai/DeepSeek-V4-Pro-0813` on `v7x-16` (`2 Hosts, TP=1, DP=16 + EP`)

Validated nightly across 2 TPU v7x hosts (`2x2x2` topology, 16 logical devices) with fused EP MoE v2 and W4A8 MoE weight requantization ([`scripts/vllm/benchmarking/configs/deepseek-v4-pro-dp16-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/deepseek-v4-pro-dp16-ep.sh)):

**Server:**

```bash
export MOE_REQUANTIZE_WEIGHT_DTYPE=fp4
export MOE_REQUANTIZE_BLOCK_SIZE=512
export TPU_ROPE_CACHE_ROW_MAJOR=1
export TPU_MOE_HASH_TABLE_ROW_MAJOR=1
export USE_MOE_FUSED_EP_KERNEL=1
export MOE_FUSED_EP_ENABLE_W4A8=1
export MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE=2
export TPU_MOE_SKIP_PADDED_TOKENS=1
export RAGGED_GATHER_REDUCE_VERSION=v3
export LIBTPU_INIT_ARGS="--xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false --xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_tpu_enable_async_collective_merger=false --xla_enable_async_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=262144"

vllm serve deepseek-ai/DeepSeek-V4-Pro-0813 \
  --tensor-parallel-size 1 \
  --data-parallel-size 16 \
  --enable-expert-parallel \
  --enable-ep-weight-filter \
  --safetensors-load-strategy prefetch \
  --quantization deepseek_v4_fp8 \
  --kv-cache-dtype fp8_e4m3 \
  --trust-remote-code \
  --max-model-len 9216 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 256 \
  --no-enable-prefix-caching \
  --gpu-memory-utilization 0.90 \
  --async-scheduling \
  --generation-config="vllm" \
  --override-generation-config='{"do_sample": false, "temperature": 0.0, "model": "deepseek-ai/DeepSeek-V4-Pro-0813"}' \
  --port 8000
```

> [!IMPORTANT]
> **Ray Multi-Host Environment Propagation**: When launching across a 2-host Ray cluster (`TPU_MULTIHOST_BACKEND=ray`), set `VLLM_RAY_EXTRA_ENV_VARS_TO_COPY` so non-`VLLM_`-prefixed model and kernel variables are forwarded to every Ray DP engine actor:
>
> ```bash
> export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="MOE_REQUANTIZE_WEIGHT_DTYPE,MOE_REQUANTIZE_BLOCK_SIZE,TPU_ROPE_CACHE_ROW_MAJOR,TPU_MOE_HASH_TABLE_ROW_MAJOR,USE_MOE_FUSED_EP_KERNEL,MOE_FUSED_EP_ENABLE_W4A8,MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE,TPU_MOE_SKIP_PADDED_TOKENS,RAGGED_GATHER_REDUCE_VERSION,LIBTPU_INIT_ARGS"
> ```
>
> When streaming the 805 GiB checkpoint from GCS via `--load-format runai_streamer`, also pass `--model-loader-extra-config '{"memory_limit":4294967296,"concurrency":8}'` to cap per-rank host streamer buffers. See [Multi-Host Serving](../user_guide/multihost.md) for full `mp` and `ray` cluster setup details.

**Benchmark Client (`8k` input / `1k` output):**

```bash
vllm bench serve \
  --backend vllm \
  --model deepseek-ai/DeepSeek-V4-Pro-0813 \
  --tokenizer deepseek-ai/DeepSeek-V4-Pro-0813 \
  --trust-remote-code \
  --dataset-name random \
  --random-input-len 8192 \
  --random-output-len 1024 \
  --num-prompts 2048 \
  --random-range-ratio 0 \
  --ignore-eos \
  --max-concurrency 1024
```

### `zai-org/GLM-5.2-FP8` on `v7x-16` (`2 Hosts, TP=1, DP=16 + EP`)

Validated nightly in [`scripts/vllm/benchmarking/configs/glm-5.2-fp8-dp16-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/glm-5.2-fp8-dp16-ep.sh):

```bash
vllm serve zai-org/GLM-5.2-FP8 \
  --tensor-parallel-size 1 \
  --data-parallel-size 16 \
  --enable-expert-parallel \
  --enable-ep-weight-filter \
  --safetensors-load-strategy prefetch \
  --kv-cache-dtype fp8 \
  --max-model-len 9216 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --port 8000
```

### `moonshotai/Kimi-K3` on `v7x-32` (`4 Hosts, TP=32 + EP`)

Validated nightly in [`scripts/vllm/benchmarking/configs/kimi-k3-tp32-ep.sh`](https://github.com/vllm-project/vllm-torchtpu/blob/main/scripts/vllm/benchmarking/configs/kimi-k3-tp32-ep.sh):

```bash
vllm serve moonshotai/Kimi-K3 \
  --tensor-parallel-size 32 \
  --enable-expert-parallel \
  --enable-ep-weight-filter \
  --trust-remote-code \
  --language-model-only \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --model-loader-extra-config '{"memory_limit":17179869184}' \
  --kv-cache-dtype fp8 \
  --block-size 256 \
  --max-model-len 10240 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.82 \
  --compilation-config '{"compile_sizes":[1,8,8192]}' \
  --async-scheduling \
  --port 8000
```
