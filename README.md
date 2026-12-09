# DeepSeek-V4.1-Flash-1017 — FITQ 1.0 `PP=4` Recipe (PCIe Gen2 ×4)

<p align="center">
  <img src="assets/dsv41_fitq_pp4_card.png" alt="DeepSeek-V4.1-Flash-1017 FITQ 1.0 PP=4 Benchmark & Architecture Card" width="100%"/>
</p>

A production **Pipeline-Parallel (`PP=4`, `TP=1`)** serving recipe, runtime patch set, and custom `kT3` MoE CUDA kernel for running **[DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw](https://huggingface.co/mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw)** on **4× stock 64 GiB NVIDIA CMP 170HX** GPUs over **PCIe Gen2 ×4** links — with native vision, tool calling, reasoning, and DSpark (`k=7`) speculative decoding.

---

## Why `PP=4` Over PCIe Gen2 ×4?

Stock CMP 170HX cards are limited to **PCIe Gen2 ×4** (`~1–1.5 GB/s` effective). Tensor Parallelism (`TP=4`) requires two all-reduces per transformer layer (80+ collective syncs per token), stalling on narrow PCIe links.

**Pipeline Parallelism (`PP=4`, `9,11,11,9`)** eliminates every TP all-reduce and sends only **3 tiny point-to-point activation hops per step**, compressed to **INT8 (`g=128`)** via persistent ring buffers (`1.62×` fewer PCIe bytes, `43.5 dB` SQNR):

| Topology (4× CMP 170HX, PCIe Gen2 ×4) | Single-User Decode | 4K Uncached Prefill | 16K Uncached Prefill | 32K Uncached Prefill |
| --- | ---: | ---: | ---: | ---: |
| Stock `PP=4` | `53.7 tok/s` | `2,050 tok/s` | `2,421 tok/s` | — |
| Tuned `TP=2 × PP=2` | `63.7 tok/s` | `1,141 tok/s` | `1,445 tok/s` | — |
| Tuned `TP=4` | `72.9 tok/s` | `982 tok/s` | `917 tok/s` | — |
| **Optimized `PP=4` (this recipe)** | **`85–127+ tok/s`** *(often 100+ live, up to 135)* | **`2,698 tok/s`** | **`3,911 tok/s`** | **`3,928 tok/s`** |

---

## Measured Throughput & Capabilities

| Workload | Result | Notes |
| --- | ---: | --- |
| **Single-user decode** | **`85–127+ tok/s`** | Frequently `100+ tok/s` live (peaks up to `135 tok/s` on structured/tool output) |
| **4K / 8K uncached prefill** | **`2,698` / `3,408 tok/s`** | `MAX_BATCHED_TOKENS=2048` |
| **16K / 32K uncached prefill** | **`3,911` / `3,928 tok/s`** | Cold prompts |
| **16K prefix-cached prefill** | **`40,357 tok/s`** | Real multi-turn sessions average `25K+ tok/s` at ~93% prefix hit rate |
| **2 / 4 / 8-user concurrent burst** | **`121.5` / `206.9` / `319–340 agg tok/s`** | All 8-user decode sizes (`M <= 64`) stay on the 8-row `kT3` kernel |
| **Native vision** | **3/3 exact** (`75–103 tok/s`) | All 259 BF16 vision tensors included in `model.fitq` |
| **Tool calling & JSON** | **Verified** | `--tool-call-parser deepseek_v41`, `--reasoning-parser deepseek_v41` |

---

## Memory & Storage Footprint

- **VRAM (`4× 64 GiB` = `256 GiB` total)**:
  - Model GPU weights (`~3.05 bpw` FITQ 1.0 + Hybrid BF16 dense trunk): **`~202 GiB`** total across 4 stages (`9,11,11,9` split: `~48 / 57 / 57 / 49 GiB`).
  - Remaining **`~35–45 GiB`** across the 4 cards holds the compressed MLA KV cache (`~6 KiB/tok` BF16), supporting `131K–262K+` context.
- **Host RAM (`~32–48 GiB` required — no 240 GiB RAM needed)**:
  - Uses `VLLM_ENGRAM_PLACEMENT=ssd` with `VLLM_ENGRAM_ROW_CACHE_GIB=14` (`~7.9 GiB` host staging per Engram layer at L1 & L14), running comfortably inside a `--memory=48g` container limit on an NVMe SSD.
  - If you have `240+ GiB` of host RAM free, you can set `VLLM_ENGRAM_PLACEMENT=ram` to eliminate cold-token SSD lookup latency.
- **Disk**: `472.86 GB` for `model.fitq` ([mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw](https://huggingface.co/mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw)).

---

## Quantization Quality (Held-Out `fitq.eval`)

Evaluated against `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`11,269` scored assistant tokens across 16 held-out documents in 6 domains, 40 layers / `30,845` tensors):

| Metric | Overall |
| --- | ---: |
| **Mean Forward KL Divergence** | **`0.0362 nats/token`** *(median `0.0077`)* |
| **Top-1 Agreement** | **`94.96%`** |
| **Top-5 Agreement** | **`99.81%`** |
| **High-Confidence Flips (≥90% prob)** | **`6 / 6,888` (`0.087%`)** |
| **Perplexity (Orig → FITQ)** | **`3.089 → 3.122` (`+1.06%`)** |

| Domain | Mean KL | Top-1 | Top-5 | HC Flips | Δ PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Tools** | `0.0022` | 98.20% | 100.00% | 0 / 379 | +0.50% |
| **Structured** | `0.0025` | 100.00% | 100.00% | 0 / 207 | -1.72% |
| **Math** | `0.0062` | 97.27% | 100.00% | 0 / 1,501 | +0.34% |
| **Chat** | `0.0186` | 96.06% | 100.00% | 0 / 2,017 | +0.29% |
| **Code** | `0.0322` | 96.92% | 99.95% | 5 / 1,766 | +1.55% |
| **Multilingual** | `0.0934` | 89.33% | 99.29% | 1 / 1,018 | +2.50% |

---

## vLLM Engine & What's in `patches/`

This recipe runs on top of a **FITQ 1.0-enabled [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx)** build (base container `ghcr.io/morrowmake/vllm-cmp170hx` with the `vllm-sm80` plugin and `csrc/fitq` CUDA extension).

### 1. Custom 8-Row `kT3` MoE CUDA Kernel (`patches/0001-fitq-moe-smallm-n128-t3-kernel.patch`)
- **Problem**: Stock `csrc/fitq/moe_fused.cu` only has a register-resident fused small-M kernel for `kT4` (`4.0 bpw`), leaving 100% of DeepSeek-V4.1-Flash's `30,720` `kT3` (`3.0 bpw`) experts on the slower two-step `stage_i32` HBM path.
- **Fix**: Adds `moe_smallm_n128_t3_kernel` — register-resident 24-word `__ldcg` + warp-shuffle decode, zero weight SMEM, zero `stage_i32` HBM round-trip, fused BF16 epilogue, and **8-row tiles (`block_rows = 8`, `A <= 384`, `M <= 64`)** utilizing all 8 native `mma_m16n8k32` row groups at 4 CTAs/SM.
- **Verified parity & speedup (`sm_80` + `sm_120`)**: **100% bit-exact (`max_diff = 0.000000`)** across `M = 1..48`, **`2.21×` faster at `M=1`**, **`3.07×` faster at `M=8`**, **`2.81×` at `M=16`**, and **`1.04×–1.08×` faster at `M=24..48`** vs. padded 16-row SMEM.
- Upstream issue: [Morrowmake/vllm-cmp170hx#11](https://github.com/Morrowmake/vllm-cmp170hx/issues/11).

### 2. Python Runtime Patches (`patches/*.py`)
- **`fitq_quant_packed.py`** (`VLLM_FITQ_HYBRID_BF16=1`): Dequantizes the small `~4.7B` always-read dense/attention trunk once at load time to native cuBLASLt BF16 (`~1.2 GiB`/GPU net), freeing packed dense buffers with zero quality loss.
- **`pp_hop_fast.py`** (`VLLM_PP_HOP_QUANT=int8`): Persistent 2-slot send/recv ring buffers + fused Triton `g=128` INT8 activation hop compression over PCIe Gen2 ×4.
- **`sm80_attn_fused_pp.py` & `sm80_attn_pipeline_pp.py`**: Unlocks 64-head / 32-head fused `sm_80` decode attention & attention pipelining under `TP=1, PP=4` (lifting hardcoded `TP=4` 16-head assumptions).
- **`dsv41_model_pp4.py` & `dsv41_attention_pp4.py`**: Enables `PP=4` and `PP=5+` Layer-8 / Layer-20 KV+IndexK mirror routing (including intermediate-stage mirror relay for `PP >= 5`).
- **`dspark_utils_fitq.py`**: Clean DSpark `k=7` speculative drafter integration with FITQ models under `PP > 1`.

---

## Rebuilding `_fitq_C.abi3.so` (Optional, Recommended)

After applying `patches/0001-fitq-moe-smallm-n128-t3-kernel.patch` to `csrc/fitq/moe_fused.cu`, rebuild `_fitq_C.abi3.so` for `sm_80` (or `8.0;12.0` for Ampere + Blackwell):

```bash
docker run --rm --entrypoint python3 \
  -v /path/to/csrc/fitq:/src/fitq:ro \
  -v /tmp/fitq_build:/build \
  -v /path/to/out:/out \
  -v "$(pwd)/scripts/build_fitq_ext.py:/build_fitq_ext.py:ro" \
  -e HOME=/tmp -e TORCH_EXTENSIONS_DIR=/build \
  <your-vllm-fitq-image> \
  /build_fitq_ext.py --src /src/fitq --build-dir /build --out /out --arch-list "8.0;12.0" --max-jobs 4
```

Then pass `FITQ_EXT_SO=/path/to/out/_fitq_C.abi3.so` to `./run.sh`.

---

## Quickstart

1. Download the FITQ 1.0 checkpoint from Hugging Face:
   ```bash
   hf download mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw --local-dir /models/DeepSeek-V4.1-Flash-1017-FITQ
   ```
2. Launch `PP=4` on 4× 64 GiB GPUs:
   ```bash
   IMAGE="<your-vllm-fitq-image>" \
   MODEL_DIR="/models/DeepSeek-V4.1-Flash-1017-FITQ" \
   FITQ_EXT_SO="/path/to/_fitq_C.abi3.so" \
   PORT=8000 \
   ./run.sh
   ```
3. Wait for `/health`:
   ```bash
   curl -sf http://127.0.0.1:8000/health && echo "READY"
   ```

---

## Credits & License

- **Base model**: [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT)
- **FITQ 1.0 format & vLLM CMP 170HX stack**: [Morrowmake/fitq](https://github.com/Morrowmake/fitq) & [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx)
- **Recipe & patches**: MIT License (see `LICENSE`)
