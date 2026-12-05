# Qwen4-35B-A3B: wide batch and CUDA defaults

This fork adds a wider batch verifier (up to 128 rows) and CUDA paths for the `q4_lite` shape on top of Strata 0.2.27. Stock Strata 0.2.27 supports `-DSTRATA_WINDOW_MAX_T=auto|8|12|16`, with CUDA `auto` defaulting to 8 rows. The examples below need a compatible trunk GGUF, expert pack, PLE table and expert profile. See [Qwen4-35B-A3B](QWEN4_35B.md) and [NVFP4](NVFP4.md) for model preparation. Replace every `/path/to/` value with your own file or directory.

## Download and run (Linux x86_64 CUDA 13)

Prebuilt Linux x86_64 binaries (`strata` and `strata-vision`, compiled with `STRATA_PORTABLE=ON`, `STRATA_WINDOW_MAX_T=128`, `STRATA_NATIVE_EXPERTS=ON`, `STRATA_Q6K_EXPERTS=ON`, and cubins for `sm_80`, `sm_86`, `sm_89`, `sm_120` + `compute_120` PTX) are published under [GitHub Releases](https://github.com/Noir-Lime/Strata/releases/latest).

**Requirements:** Linux x86_64 (glibc 2.39+ / Ubuntu 24.04 or equivalent), NVIDIA driver `>= 580`, Python 3.10+, and an Ampere/Ada/Blackwell GPU (`sm_80` / `sm_86` / `sm_89` / `sm_120`). The tarball bundles the CUDA 13 runtime libraries (`libcudart`, `libcublas`, `libcublasLt`) next to the binaries with `$ORIGIN` RPATH, so no system CUDA Toolkit installation is required.

```sh
curl -fsSLO https://github.com/Noir-Lime/Strata/releases/download/v0.2.27-qwen4-fast/strata-qwen4-fast-v0.2.27-linux-x86_64-cuda13.tar.gz
curl -fsSLO https://github.com/Noir-Lime/Strata/releases/download/v0.2.27-qwen4-fast/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
tar -xzf strata-qwen4-fast-v0.2.27-linux-x86_64-cuda13.tar.gz
cd strata-qwen4-fast-v0.2.27-linux-x86_64-cuda13

python3 -m venv .venv
.venv/bin/pip install -r terminal/requirements.txt
./bin/strata --help
```

Edit one of the bundled configs in `examples/` (`qwen4-solo-1m-df2.json`, `qwen4-batch-b128.json`, or `qwen4-dp2-3gpu.json`) with your local model paths, then start the OpenAI + Anthropic compatible server:

```sh
.venv/bin/python terminal/serve/server.py --engine strata --config examples/qwen4-solo-1m-df2.json --port 8080
```

## Model preparation

Prepare a compatible Qwen4-35B-A3B trunk GGUF, expert pack, PLE shard, and uniform expert profile (40 layers × 256 experts):

**Option A — NVFP4 (recommended on RTX 50 / 40 / 30 cards, 16.9 GiB experts):**

`nvfp4_convert.py` additionally needs `torch`, `safetensors`, and `transformers` (`.venv/bin/pip install torch safetensors transformers`).

```sh
# 1. Convert a ModelOpt NVFP4 checkpoint (e.g. RadixArk/Qwen4-35B-A3B-NVFP4) and pack its experts
.venv/bin/python terminal/tools/nvfp4_convert.py --model /path/to/Qwen4-35B-A3B-NVFP4 --outfile qwen4-nvfp4-trunk40.gguf
.venv/bin/python terminal/tools/iq_pack.py --gguf qwen4-nvfp4-trunk40.gguf --out pack-nvfp4 --compat-bf16

# 2. Generate the 40x256 uniform expert profile
.venv/bin/python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out expert-profile-40x256.bin

# 3. Optional: pack DFlash2 Q8 drafter (e.g. RadixArk/Qwen4-35B-A3B-Dflash2) for fast solo 1M-ctx decode
.venv/bin/python terminal/tools/dflash2_pack.py /path/to/Qwen4-35B-A3B-Dflash2/model.safetensors /path/to/Qwen4-35B-A3B-Dflash2/config.json df2-qwen4-q8.pack
```

The `--ple-gguf` flag takes the shard-2 PLE file (for example `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` from Unsloth).

**Option B — Unsloth K-quant GGUF (e.g. `UD-Q4_K_XL`):**

```sh
.venv/bin/python terminal/tools/qwen4_split_gguf.py --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out q4kxl-trunk40.gguf
.venv/bin/python terminal/tools/iq_pack.py --gguf q4kxl-trunk40.gguf --out pack-q4kxl --compat-bf16
.venv/bin/python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out expert-profile-40x256.bin
```

## Build from source

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_PORTABLE=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=128 \
  '-DCMAKE_CUDA_ARCHITECTURES=80;86;89;120'
cmake --build build-q4lite --target strata -j
```

Choose the architectures for your cards. A 128-row build can use more memory than a narrower build; requesting 128 slots does not guarantee they fit. The engine may reduce the slot count to fit available memory.

## Defaults

On CUDA `q4_lite` builds, `STRATA_QWEN4_FAST` selects the preset before the model and verifier start. All visible CUDA devices must have compute capability 8.0 or later; Blackwell-specific settings require all visible devices to be 12.0 or later.

| Value | Preset |
| --- | --- |
| unset or `1` | Base settings plus rounding-changing paths; wide non-MTP batches of at least 16 slots also use the batch turbo settings. |
| `exact` | Base settings intended to preserve bits; it does not automatically enable HC weight quantization, dense split-K, the FP16 selector, MXFP8 prefill or the batch turbo set. |
| `0` or `off` | Do not apply this preset. Other Strata defaults still apply. |

An individual environment value always takes precedence over the preset. For example, `STRATA_QWEN4_FAST=exact STRATA_HC_Q8=0` selects the base preset and explicitly disables the Q8 HC path. DFlash2 and batch MTP do not receive the wide-batch turbo set; FP16 GDN also requires grouped GDN and self-commit. The `exact` name describes the selected base switches, not a guarantee of identical output for every model pack, hardware combination or other explicitly enabled setting. Validate output and quality for the intended workload.

## Serve one long-context request

Save this as `qwen4-solo.json`. The DFlash2 pack must match the target model and use block-input taps.

```json
{
  "arch": "qwen4exp_q4_lite",
  "exe": "build-q4lite/strata",
  "drafting": "manual",
  "gpu": [0],
  "args": ["--pack", "/path/to/pack-nvfp4",
           "--native", "/path/to/qwen4-nvfp4-trunk40.gguf",
           "--native-dense-gguf", "/path/to/qwen4-nvfp4-trunk40.gguf",
           "--ple-gguf", "/path/to/qwen4-ple.gguf",
           "--expert-profile", "/path/to/expert-profile.bin", "--expert-cache", "auto",
           "--prefill", "2048", "--max-context", "1048576",
           "--kv", "int8", "--kv-resident", "20480",
           "--spec", "8", "--draft", "dflash2",
           "--draft-model", "/path/to/df2-qwen4-q8.pack", "--draft-tap", "block-input"]
}
```

```sh
terminal/.venv/bin/python terminal/serve/server.py --engine strata --config qwen4-solo.json --port 8080
```

## Serve concurrent requests on one GPU

Save as `qwen4-batch.json`. This is a short-context, non-MTP example: the requested slots and the prompt workspace must fit alongside the model.

```json
{
  "arch": "qwen4exp_q4_lite",
  "exe": "build-q4lite/strata",
  "drafting": "manual",
  "gpu": [0],
  "args": ["--pack", "/path/to/pack-nvfp4",
           "--native", "/path/to/qwen4-nvfp4-trunk40.gguf",
           "--native-dense-gguf", "/path/to/qwen4-nvfp4-trunk40.gguf",
           "--ple-gguf", "/path/to/qwen4-ple.gguf",
           "--expert-profile", "/path/to/expert-profile.bin", "--expert-cache", "auto",
           "--batch", "128", "--max-context", "1024", "--kv", "int8",
           "--prefill", "2048", "--no-prefill-borrow", "--spec", "2"]
}
```

```sh
terminal/.venv/bin/python terminal/serve/server.py --engine strata --config qwen4-batch.json --port 8080
```

## Two replicas

For two single-card replicas, set `"gpu": [0, 1]` in the batch config and start the server with `--replicas 2`. Each card needs enough memory for its own engine and slots.

```sh
terminal/.venv/bin/python terminal/serve/server.py --engine strata --config qwen4-batch.json --replicas 2 --port 8080
```

For different card groups or slot counts, use an explicit `replicas` list instead of `--replicas`. Save this as `qwen4-replicas.json`: one engine uses GPUs 0 and 1 with a layer split, and the other uses GPU 2.

```json
{
  "arch": "qwen4exp_q4_lite",
  "exe": "build-q4lite/strata",
  "drafting": "manual",
  "args": ["--pack", "/path/to/pack-nvfp4",
           "--native", "/path/to/qwen4-nvfp4-trunk40.gguf",
           "--native-dense-gguf", "/path/to/qwen4-nvfp4-trunk40.gguf",
           "--ple-gguf", "/path/to/qwen4-ple.gguf",
           "--expert-profile", "/path/to/expert-profile.bin", "--expert-cache", "auto",
           "--max-context", "1024", "--kv", "int8", "--prefill", "2048",
           "--no-prefill-borrow", "--spec", "2"],
  "replicas": [
    {"gpus": [0, 1], "args": ["--layer-split", "auto", "--batch", "64"]},
    {"gpus": [2], "args": ["--batch", "128"]}
  ]
}
```

```sh
terminal/.venv/bin/python terminal/serve/server.py --engine strata --config qwen4-replicas.json --port 8080
```

The router prefers replicas with available capacity, uses observed prefill speed when measurements are available, and keeps prompt-prefix affinity where practical. Decode speed breaks idle ties when prefill measurements are incomplete. Slot capacity, cache residency and throughput depend on the cards and workload; tune each replica's batch size and context for its memory.

## Optimization areas

| Area | Paths in this fork |
| --- | --- |
| NVFP4 decode | Sub-warp down and gate/up kernels, scale lookup table. |
| Dense projections | INT8 tensor cores, asynchronous copies, split-K, activation caching and stacked projections. |
| GDN | Deferred batch state write-back with FP32 or FP16 state. |
| Hyper-connections | Q8 staging, wider row tiles and banked up-projection paths. |
| Attention and routing | QSA grouped attention up to 64 slots, direct-grid scoring, and an expert-indexed resident plan. |
| Batch execution | Fixed-layout CUDA graphs and grouped PLE work. |
| Drafting and prefill | DFlash2 causal attention and Blackwell MXFP8 K-quant prefill. |
| BF16 projections | cuBLAS paths for PLE, router and indexer in eligible wide batches. |

Some paths change rounding or require specific shapes, devices or settings. Standalone open upstream PRs on `Niko1221/Strata` covering individual pieces of this work include `#7810` (DFlash2 causal attention), `#7812` (batched 256/8 router), `#7813` (Blackwell MXFP8 K-quant prefill), `#7815` (wide `T=16` verifier), `#7816` (NVFP4 512-wide sub-warp decode), `#7817` (`RPW=2` Q8 HC-down), `#7823` (slot-grouped GDN conv), `#7824` (slot-grouped QSA KV/idx append), `#7825` (capacity/speed replica routing), `#7827` (wide `lm_head` + dense TC width gate), `#7833` (dense INT8 TC split-K), `#7834` (staged Q8 HC-up), `#7836` (per-device prefill plan), `#7838` (dense INT8 TC `cp.async`), `#7841` (tiled GDN `ab`), `#7846` (grouped Layer-1 PLE), `#7848` (stacked dense projections), `#7850` (direct-grid QSA scoring), `#7856` (batched slot sampler), `#7857` (fixed-layout batch graph), `#7861` (deferred GDN write-back), `#7866` (24-slot QSA attention), `#7867` (batch PLE overlap), `#7878` (cuBLAS BF16 PLE/router), `#7879` (64-slot QSA attention), `#7949` (prefill DFlash2 block-input taps), and `#7961` (MXFP8 transient HC scratch cache fix). All 27 are open upstream PRs, not merged upstream.

## Benchmarks

All numbers below were measured on `Qwen4-35B-A3B` NVFP4 (`Q8_0` dense, `IQ4_NL` PLE, `--kv int8`, 10,240/10,240 resident experts, CUDA 13.4, driver 615.71.09, greedy `temperature=0`, `n=3` runs, reporting `median (min–max)`). Fork arms use the default `STRATA_QWEN4_FAST` preset with no manual per-kernel environment overrides unless noted.

### Batched throughput (`--max-context 1024`, `max_tokens=512`, `enable_thinking=false`)

Steady throughput prorates each request's generated tokens over `[t_ramp, t_drain]` (from when all `CONC` slots have emitted their first token until the last request is dispatched). End-to-end (`e2e`) includes full ramp-up, admissions, and tail drain.

| Configuration | GPUs | Batch / Client load | E2E tok/s median (min–max) | Steady tok/s median (min–max) | Batch captures |
| --- | --- | --- | ---: | ---: | ---: |
| Stock Strata 0.2.27 default build (`T=8`, `--batch 8`) | 1× RTX 5090 | `b8`, `CONC=8`, `N=64` | `657.4` (`652.6–657.7`) | `658.2` (`654.7–658.6`) | `133` |
| Stock Strata 0.2.27 default build (`T=8`, `--batch 8 --batch-mtp`) | 1× RTX 5090 | `b8`, `CONC=8`, `N=64` | `535.6` (`530.9–537.8`) | `538.3` (`532.7–540.2`) | `49` |
| Stock Strata 0.2.27 opt-in build (`-DSTRATA_WINDOW_MAX_T=12`, `--batch 12`) | 1× RTX 5090 | `b12`, `CONC=12`, `N=96` | `638.5` (`631.3–639.1`) | `639.4` (`634.0–639.8`) | `33` |
| Stock Strata 0.2.27 opt-in build (`-DSTRATA_WINDOW_MAX_T=12`, `--batch 12 --batch-mtp`) | 1× RTX 5090 | `b12`, `CONC=12`, `N=96` | `536.4` (`535.7–538.1`) | `539.2` (`538.4–540.0`) | `73` |
| Stock Strata 0.2.27 opt-in build (`-DSTRATA_WINDOW_MAX_T=16`, `--batch 16`) | 1× RTX 5090 | `b16`, `CONC=16`, `N=128` | `692.8` (`682.7–692.9`) | `693.7` (`686.8–693.9`) | `45` |
| Stock Strata 0.2.27 opt-in build (`-DSTRATA_WINDOW_MAX_T=16`, `--batch 16 --batch-mtp`) | 1× RTX 5090 | `b16`, `CONC=16`, `N=128` | `536.6` (`534.1–537.2`) | `538.8` (`536.1–539.2`) | `97` |
| Fork (`STRATA_QWEN4_FAST=exact`) | 1× RTX 5090 | `b64`, `CONC=64`, `N=192` | `1,625.7` (`1,575.6–1,625.8`) | `1,685.8` (`1,652.0–1,686.8`) | `1` |
| Fork (default zero-config) | 1× RTX 5090 | `b128`, `CONC=128`, `N=256` | `2,710.3` (`2,491.8–2,717.5`) | `3,017.9` (`2,816.3–3,032.6`) | `1` |
| Fork 2-replica DP2 (`5090` + `3090+5080`, `--layer-split 24`) | 3 GPUs | `b256`, `CONC=256`, `N=512` | `3,043.0` (`2,938.1–3,129.6`) | `4,414.7` (`4,168.9–4,530.9`) | `1 / 4` |

### Other single-GPU cards (`1× RTX 3090 24 GB` and `1× RTX 5080 16 GB`, `--max-context 1024`, `max_tokens=512`, `n=3`)

On 24 GB and 16 GB cards, optimal batch size trades off slot memory against resident expert slots (`b32–b64` on 24 GB, `b16–b32` on 16 GB). On the 16 GB RTX 5080, roughly 46–53% of experts fit in VRAM and Strata's adaptive cache serves 93.8–96.0% of routed hits from VRAM while the remaining misses run on the 24-core host CPU.

| Card & Configuration | Resident experts | Batch / Client load | E2E tok/s median (min–max) | Steady tok/s median (min–max) | Captures |
| --- | --- | --- | ---: | ---: | ---: |
| 1× RTX 3090 — Stock `0.2.27` default (`T=8`) | `10,240/10,240` (`100%`) | `b8`, `CONC=8`, `N=32` | `342.2` (`340.9–342.3`) | `343.1` (`342.3–343.2`) | `25` |
| 1× RTX 3090 — Stock `0.2.27` opt-in (`T=16`) | `9,982/10,240` (`97.5%`) | `b16`, `CONC=16`, `N=48` | `361.2` (`358.8–361.7`) | `363.3` (`361.1–363.7`) | `139` |
| 1× RTX 3090 — Fork (`STRATA_QWEN4_FAST=exact`) | `9,181/10,240` (`89.7%`) | `b32`, `CONC=32`, `N=96` | `564.0` (`555.5–564.4`) | `575.0` (`568.5–576.1`) | `4` |
| 1× RTX 3090 — Fork (default zero-config, `b32`) | `9,597/10,240` (`93.7%`) | `b32`, `CONC=32`, `N=96` | `867.6` (`853.5–869.1`) | `883.3` (`873.2–884.9`) | `5` |
| 1× RTX 3090 — Fork (default zero-config, `b48`) | `9,014/10,240` (`88.0%`) | `b48`, `CONC=48`, `N=96` | `853.4` (`823.2–853.9`) | `890.6` (`859.6–890.6`) | `5` |
| 1× RTX 3090 — Fork (default zero-config, `b64`) | `8,431/10,240` (`82.3%`) | `b64`, `CONC=64`, `N=128` | `852.4` (`825.6–855.1`) | `900.2` (`876.6–902.8`) | `5` |
| 1× RTX 5080 — Stock `0.2.27` default (`T=8`) | `5,456/10,240` (`53.3%`) | `b8`, `CONC=8`, `N=32` | `366.3` (`364.3–371.3`) | `367.5` (`363.0–373.1`) | `25` |
| 1× RTX 5080 — Stock `0.2.27` opt-in (`T=16`) | `5,057/10,240` (`49.4%`) | `b16`, `CONC=16`, `N=48` | `401.6` (`392.7–402.4`) | `403.9` (`396.9–404.1`) | `49` |
| 1× RTX 5080 — Fork (`STRATA_QWEN4_FAST=exact`, `b16`) | `5,054/10,240` (`49.4%`) | `b16`, `CONC=16`, `N=48` | `569.7` (`568.7–579.7`) | `575.3` (`574.2–585.0`) | `5` |
| 1× RTX 5080 — Fork (default zero-config, `b16`) | `5,257/10,240` (`51.3%`) | `b16`, `CONC=16`, `N=48` | `638.9` (`630.4–642.2`) | `642.9` (`642.9–646.6`) | `5` |
| 1× RTX 5080 — Fork (default zero-config, `b32`) | `4,674/10,240` (`45.6%`) | `b32`, `CONC=32`, `N=96` | `743.7` (`729.7–745.5`) | `754.1` (`747.1–760.5`) | `5` |

### Solo 1M-context interactive (`1× RTX 5090`, `--max-context 1048576 --kv int8 --kv-resident 20480`, `n=3`)

| Configuration | Code `think=off` tok/s | Code `think=high` tok/s | 122K TTFT (s) | 122K decode tok/s | 122K needle pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock Strata 0.2.27 (MTP `--spec 2`) | `388.2` (`382.2–399.0`) | `363.2` (`347.8–372.1`) | `7.89` (`7.89–7.92`) | `363.5` (`362.8–367.6`) | `3/3` |
| Fork default (MTP `--spec 2`) | `417.8` (`402.9–435.9`) | `387.5` (`363.3–395.2`) | `7.04` (`7.03–7.08`) | `385.8` (`376.5–389.0`) | `3/3` |
| Fork default (DFlash2 Q8, `--draft-tap block-input`) | `582.0` (`578.1–597.8`) | `438.3` (`391.9–496.9`) | `6.93` (`6.93–6.96`) | `643.1` (`492.9–659.0`) | `3/3` |

### Quality checks

- **`tools/quant_quality.py` (4,995 positions vs Stock Strata 0.2.27, `--gpu-experts`):**
  - `STRATA_QWEN4_FAST=exact`: `100.00%` top-1 agreement, `KL = 0.00000` (`p99 = 0.0000`), `PPL = 6.240` (ref `6.240`).
  - Default preset (`STRATA_QWEN4_FAST` unset): `93.49%` top-1 agreement, `KL = 0.05704`, `PPL = 6.266` (ref `6.240`; delta comes from `STRATA_HC_Q8=1` quantizing BF16 HC weights to `Q8_0` on load).
- **128-prompt concurrent greedy (`temperature=0`, 32 math / 32 unit-tested Python / 32 JSON extraction / 32 technical prose):**
  - Stock `0.2.27` (`b8`): `62/96` verifiable (`27/32` math, `31/32` code, `4/32` extract), `32/32` clean prose; stock rerun matched `128/128` outputs byte-for-byte.
  - Fork `exact` (`b64`): `63/96` verifiable (`28/32` math, `31/32` code, `4/32` extract; `0` regressions vs stock), `81/128` byte-identical, `32/32` clean prose.
  - Fork default (`b128`): `68/96` verifiable (`27/32` math, `31/32` code, `10/32` extract), `62/128` byte-identical, `32/32` clean prose, `0` empty or degenerate outputs.
