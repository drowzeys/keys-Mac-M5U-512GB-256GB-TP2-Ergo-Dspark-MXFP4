# Amazon Ergo 1.1T (MXFP4) + Ergo-dspark on two M5 Ultra Mac Studios — Champion v2.0

**512 GB + 256 GB M5 Ultra (1.2 TB/s unified memory), uneven TP=2 across four Thunderbolt 5 RDMA links, TensorFold native Metal engine — with prebuilt zero-build macOS ARM64 binaries.**

[Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a 1.1-trillion-parameter Mixture-of-Experts model (64 layers, 256 experts/layer, 8 routed + 1 shared per token, ~55B active parameters, 583 GB MXFP4 on disk). This repository runs it natively across a **512 GB + 256 GB M5 Ultra Mac Studio pair** with TP-sharded [Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark) speculative decoding, **no main weights stored on the 256 GB Mac's SSD** (streamed over 4× Thunderbolt 5 at ~60 s startup), and a **613 KB prebuilt ARM64 release bundle** so you can one-shot it without installing Zig or Xcode.

---

## Champion v2.0 Speed Summary (Full 64 Layers, Measured 2026-12-02)

### Headline Comparison: v1 Baseline → Tier-1 (100% Stock BF16 Dense) → **Champion v2.0**

| Workload / Metric | v1 Baseline | Tier-1 (Stock BF16) | **Champion v2.0 (`Stock k=8`)** | **Champion v2.0 (`PRUNE_4_6 / K5`)** | Speedup vs v1 |
|---|---:|---:|---:|---:|---:|
| **Prefill (8K / 32K prompt)** | `647–675 tok/s` | `1,044.1 tok/s` | **`1,044.1 tok/s`** | **`1,044.1 tok/s`** | **+61%** |
| **Short-Prompt TTFT (87–96 tok)** | `0.76 s` | `0.468–0.480 s` | **`0.476–0.486 s`** | **`0.478–0.487 s`** | **-37% TTFT** |
| **Plain Greedy Decode (no drafter)** | `20.8 tok/s` | `22.95 tok/s` | **`30.02 tok/s`** (`33.3 ms/tok`) | **`33.60 tok/s`** (`29.8 ms/tok`) | **+62%** |
| **Rust Code (`code_nothink`)** | `45.9 tok/s` | `49.05 tok/s` | `47.84 tok/s` (Q4) / `49.05` (Q8) | **`57.90 tok/s`** (`17.27 ms/tok`, `75.6%` acc) | **+26%** |
| **Python Reasoning / CoT (`code_chat`)** | `31.8 tok/s` | `32.48 tok/s` | **`35.04 tok/s`** (`28.5 ms/tok`) | **`39.82 tok/s`** (`25.11 ms/tok`, `55.3%` acc) | **+25%** |
| **Creative Essay Prose (`prose_chat`)** | `27.1 tok/s` | `30.29 tok/s` | **`32.78 tok/s`** (`30.5 ms/tok`) | **`36.71 tok/s`** (`27.24 ms/tok`, `52.8%` acc) | **+35%** |
| **DSpark 8-tok Draft Latency (`dr`)** | `~14–27 ms` | `8.0–8.5 ms` | **`7.6–8.0 ms`** | **`7.7–8.0 ms`** | **~2× faster** |
| **250K Context TTFT** | `496 s` (from `1,013 s`) | **`376.04 s`** | **`376.04 s`** | **`376.04 s`** | **1.32× (2.69× vs early)** |
| **Multi-Request Concurrency (`C=8`)** | — | **`71.88 tok/s`** | **`71.88+ tok/s`** | **`71.88+ tok/s`** | **2.15× vs Flat8** |

> All decode numbers are **255 generated tokens**, greedy, measured on the full 64-layer 1.1T model. Every drafted token is verified by the full 64-layer model (`STOCK_K8` uses 100% stock top-8 routing; `PRUNE_4_6` dynamically skips weak tail experts #5–#6/#7–#8 during decode/verify with exact renormalization while keeping prefill 100% `k=8`).

---

### Full 64-Layer Prune Sweep (`live64_tier2_packed`, `174/82` split, Q4 TP-DSpark)

| Prompt | Mode | Plain Decode | DSpark Decode | `dr` / `vf` / `ab` | Acc / Avg tok/rnd |
|---|---|---:|---:|---:|---:|
| **Rust Code** (`87 tok`) | `STOCK_K8` | `28.59 tok/s` | `47.84 tok/s` | `7.6 / 89.3 / 1.8 ms` | `73.1%`, `4.72` |
| **Rust Code** (`87 tok`) | `PRUNE_5_7` | `32.89 tok/s` | **`57.03 tok/s`** | `7.7 / 73.3 / 1.8 ms` | `78.2%`, `4.72` |
| **Rust Code** (`87 tok`) | `PRUNE_4_6` | `33.43 tok/s` | **`57.90 tok/s`** | `7.7 / 72.0 / 1.8 ms` | `75.6%`, `4.72` |
| **Python CoT** (`96 tok`) | `STOCK_K8` | `30.02 tok/s` | `35.04 tok/s` | `7.8 / 63.6 / 1.4 ms` | `54.8%`, `2.55` |
| **Python CoT** (`96 tok`) | `PRUNE_5_7` | `32.86 tok/s` | `36.99 tok/s` | `7.7 / 53.0 / 1.4 ms` | `49.8%`, `2.30` |
| **Python CoT** (`96 tok`) | `PRUNE_4_6` | `33.60 tok/s` | **`39.82 tok/s`** | `7.7 / 49.1 / 1.4 ms` | `55.3%`, `2.32` |
| **Essay Prose** (`93 tok`) | `STOCK_K8` | `29.78 tok/s` | `32.78 tok/s` | `7.8 / 57.3 / 1.3 ms` | `51.9%`, `2.18` |
| **Essay Prose** (`93 tok`) | `PRUNE_5_7` | `32.53 tok/s` | `34.20 tok/s` | `7.8 / 48.7 / 1.3 ms` | `46.8%`, `1.98` |
| **Essay Prose** (`93 tok`) | `PRUNE_4_6` | `33.16 tok/s` | **`36.52 tok/s`** | `8.0 / 48.4 / 1.3 ms` | `50.6%`, `2.11` |
| **Essay Prose** (`93 tok`) | `PRUNE_K5` | `32.85 tok/s` | **`36.71 tok/s`** | `8.0 / 51.0 / 1.4 ms` | `52.8%`, `2.22` |

---

### Full 64-Layer `8K → 250K` Context Sweep (`183/73` split, `chunk=4096`, Q4 TP-DSpark)

| Context | TTFT | Avg Prefill | Plain Decode | DSpark Bayes Decode | Acc / Avg | `dr` / `vf` / `ab` |
|---:|---:|---:|---:|---:|---:|---:|
| **8K** | **`7.85 s`** | **`1,044.0 tok/s`** | `21.86 tok/s` | **`38.17 tok/s`** | `62.2%`, `3.71` | `8.0 / 87.4 / 1.6 ms` |
| **32K** | **`31.38 s`** | **`1,044.1 tok/s`** | `21.14 tok/s` | **`36.96 tok/s`** | `67.7%`, `3.32` | `8.2 / 79.9 / 1.5 ms` |
| **64K** | **`66.80 s`** | `981.0 tok/s` | `20.16 tok/s` | **`33.53 tok/s`** | `61.8%`, `3.00` | `8.3 / 79.7 / 1.5 ms` |
| **128K** | `155.57 s` | `842.5 tok/s` | `18.26 tok/s` | **`27.57 tok/s`** | `51.3%`, `2.74` | `8.7 / 89.2 / 1.4 ms` |
| **250K** | **`376.04 s`** | `664.8 tok/s` | `15.32 tok/s` | **`25.17 tok/s`** | `55.4%`, `2.86` | `9.3 / 100.9 / 3.4 ms` |

- NAX Ring Attention (`ergo_ring_vattn`) pins 8-token DSpark draft latency flat at **`8.0–9.3 ms`** all the way from `8K` to `250K` context.

### Multi-Request Concurrency (`Keys-Concurrency-Patch` + `DFlash2 Spec-Width Taper`, 64L)

| Concurrency | Flat-8 Speculative | **Tapered (`C=1→k≤8, C=2→k≤4, C≥3→k=0`)** | Notes |
|---:|---:|---:|---|
| `C = 1` | `41.25 tok/s` | **`41.25 tok/s`** | Full speculative depth |
| `C = 2` | `26.0 tok/s` (collapsed) | **`40.90 tok/s`** (**+57%**) | Prevents MoE expert-union thrash |
| `C = 4` | — | **`56.36 tok/s`** | Verified **100% byte-identical (`96/96`)** on staggered arrivals + early exit |
| `C = 8` | `33.44 tok/s` | **`71.88 tok/s`** (**2.15×**) | Request-stable KV slots + ragged batch GQA |

---

## One-Shot Install & Run (Zero Build Needed — Prebuilt ARM64 Release)

The prebuilt macOS ARM64 bundle (**[`v2.0-champion`](https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4/releases/tag/v2.0-champion)**, `613 KB`, SHA-256 pinned) ships `tf-ergo-tp`, `ergo_shard_srv`, and `libmcdma-fabric.dylib` ready to run — **no Zig, no Xcode, no compilation required**.

On the **512 GB Mac Studio**:

```bash
git clone https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4
cd keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4

# 1. One-shot setup + Champion Fastest Recipe benchmark (downloads prebuilt binaries, discovers TB5 RDMA links,
#    mirrors the 6 GB drafter over TB5, writes ergo/pair.conf, runs full 64L Champion benchmark):
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC

# 2. Or run 100% Stock top-8 routing (no tail pruning):
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --mode stock

# 3. Other one-shot benchmarks:
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run prune-sweep   # Compare Stock k=8, PRUNE_5_7, PRUNE_4_6, PRUNE_K5 in 1 load
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run sweep         # 8K -> 250K context sweep (1,044 tok/s prefill)
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run conc          # C=1..8 concurrency benchmark
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run smoke         # Fast 4-layer link & kernel check
```

Pass `--model DIR` and `--dspark DIR` if you already downloaded the Hugging Face repos (`Amazon-FMR/Ergo` and `Amazon-FMR/Ergo-dspark`). Pass `--build` if you prefer compiling from source with Zig 0.17.0. Pass `--dry-run` to inspect every step first.

### Manual `ergo/run_pair.sh` Recipes (After One-Shot Setup)

```bash
# Champion Fastest Recipe (57.9 tok/s Rust / 39.8 CoT / 36.5 prose / 33.6 plain / 0.48s TTFT):
ergo/run_pair.sh champion ERGO_BENCH_PACK=1 ERGO_MAX=256 \
  ERGO_DSPARK=$HOME/models/Amazon-FMR-Ergo-dspark \
  ERGO_ROUTE_MIN_K=4 ERGO_ROUTE_MAX_K=6 ERGO_ROUTE_TAU=0.60 ERGO_ROUTE_P=0.78

# 100% Stock k=8 (30.0 tok/s plain / 32.8-35.0 prose-CoT / 48-49 code / 1,044 tok/s prefill):
ergo/run_pair.sh stock ERGO_BENCH_PACK=1 ERGO_MAX=256 \
  ERGO_DSPARK=$HOME/models/Amazon-FMR-Ergo-dspark

# 8K -> 250K Context Sweep (183/73 split fits 250K KV inside 214 GiB Mac B limit):
PROMPT=prose_chat.ids ergo/run_pair.sh sweep250k \
  ERGO_TP_EXPERTS=183 ERGO_CTX_SWEEP=1 ERGO_CONTEXT=251000 ERGO_SWEEP_DEC=64 \
  ERGO_DSPARK=$HOME/models/Amazon-FMR-Ergo-dspark
```

---

## How Champion v2.0 Divides the Pair

| Component | 512 GB Mac (Rank 0) | 256 GB Mac (Rank 1) |
|---|---|---|
| Routed experts (MXFP4, of 256/layer) | **174** (`183` for 250K sweep) | **82** (`73` for 250K sweep) |
| Shared expert (packed in-memory `Q8_0`) | — | **All** (`8.57 GiB`, down from `16.13 GiB` BF16) |
| Attention `QKV + O` (packed in-memory `Q8_0`) | 32 Q / 4 KV (`5.1 GiB`) | 32 Q / 4 KV (`5.1 GiB`) |
| Target `lm_head` (TP-sharded `Q8_0`) | Half vocab (`1.06 GiB`) | Half vocab (`1.06 GiB`) |
| `Ergo-dspark` 5L drafter (TP-sharded `Q4_0`, reuses target `lm_head`) | 32 Q / 4 KV (`1.66 GiB`) | 32 Q / 4 KV (`1.41 GiB`) |
| **Total Wired Memory (`174/82`, <=64K)** | **383.4 GiB** (limit 470 GiB) | **190.9 GiB** (limit 214 GiB) |
| **Total Wired Memory (`183/73`, 250K KV)** | **413.9 GiB** (limit 470 GiB) | **191.1 GiB** (limit 214 GiB) |

### Key Engineering Optimizations in Champion v2.0
1. **Parallel 64-Row MXFP4 NAX Tile Mapper (`ergo_slot_tile`) + `chunk=4096`** + **16 MiB RDMA slicing** — raised prefill from `650 → 961.6 tok/s` and cut 250K TTFT `2.69×`.
2. **Group-32 INT8 Prefill RDMA (`ergo_pair_gate_norm_ev_q8`, `cos = 0.999659`)** — halves TB5 prefill bandwidth with zero TG barriers, pushing 8K/32K prefill to **`1,044.1 tok/s`**.
3. **`BM=32` NAX Short-Prompt MoE Kernel (`ergo_xp_{up,down}_mm32`)** — cuts short-prompt TTFT from `0.76 s → 0.47 s`.
4. **Packed Single-Buffer In-Memory `Q8_0` for `shared` + `QKV/O`** — fixes the Mac B `16.13 GiB` BF16 shared-expert decode bottleneck with zero extra Residency Set buffers, jumping **stock `k=8` plain decode from `20.8 → 30.02 tok/s` (+44%)** and freeing `12.5 GiB` on Mac B for a balanced `174/82` expert split.
5. **TP-Sharded `Q8_0` Target `lm_head` + TP-Sharded `Q4/Q8` `Ergo-dspark`** — cuts 8-token draft latency from `~14 ms → 7.6–8.0 ms` while saving `> 6 GiB` on Mac A by sharing `lm_head` across target and drafter.
6. **NAX Ring Attention (`ergo_ring_vattn`)** — pins 32K-window wrapped ring attention flat at `8.0–9.3 ms` up to 250K context.
7. **Dynamic Router Tail Pruning (`ergo_route_sigmoid`)** — optional decode-only adaptive pruning (`ERGO_ROUTE_MIN_K/MAX_K/TAU/P`) with renormalization and zero-read `ERGO_NOWHERE` skipping, pushing **Rust code to `57.90 tok/s`**, **Python CoT to `39.82 tok/s`**, and **creative essay prose to `36.71 tok/s`**.
8. **Keys-Concurrency-Patch + DFlash2 Spec-Width Taper** — request-stable KV slots, ragged per-row batch kernels, and MoE concurrency taper (`71.88 tok/s` at `C=8`).

---

### Prerequisites (Checked Automatically; Script Never Uses `sudo`)
- Two M5 Ultra Mac Studios (`512 GB` + `256 GB`), macOS `27.2.1+`, joined by Thunderbolt 5 cables (measured with 4 cables).
- RDMA over Thunderbolt enabled on both Macs (`rdma_ctl enable` from macOS Recovery).
- GPU wired limits raised on both Macs before running:
  - 512 GB Mac: `sudo sysctl iogpu.wired_limit_mb=500000`
  - 256 GB Mac: `sudo sysctl iogpu.wired_limit_mb=249000`
- Passwordless SSH from the 512 GB Mac to the 256 GB Mac.
- `hf` CLI (`pip install -U huggingface_hub`) only if downloading the Hugging Face checkpoints.

## License
Apache-2.0 — see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Based on [TensorFold](https://github.com/ashhart/TensorFold) and [MCDMA](https://github.com/ashhart/MCDMA).
