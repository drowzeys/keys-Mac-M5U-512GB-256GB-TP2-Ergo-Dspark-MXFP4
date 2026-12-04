# Amazon Ergo 1.1T (`Ergo-TFQ-Balanced` & `MXFP4`) + `Ergo-dspark` on Single 512 GB or Dual M5 Ultra Mac Studios — v3.4

**Single 512 GB M5 Ultra Mac Studio (`--single`, zero second Mac, zero RDMA, `405.7–412.8 GiB` wired, up to 100K+ context — `31.47 tok/s` Rust, `23.84 tok/s` CoT, `23.11 tok/s` Prose, `19.55–20.16 tok/s` Plain) OR 512 GB + 256 GB M5 Ultra even/balanced TP=2 across four Thunderbolt 5 RDMA links — TensorFold native Metal engine with prebuilt zero-build macOS ARM64 binaries auto-detecting both `TensorFold/Ergo-TFQ-Balanced` (3.0 bpw TFQ5) and `Amazon-FMR/Ergo` (MXFP4).**

This repository runs the 1.1-trillion-parameter Amazon Ergo Mixture-of-Experts model (64 layers, 256 experts/layer, 8 routed + 1 shared per token, ~55B active parameters) natively on either a **single 512 GB M5 Ultra Mac Studio** (`TensorFold/Ergo-TFQ-Balanced`, `426.4 GiB`, zero second Mac, zero RDMA) or a **512 GB + 256 GB M5 Ultra Mac Studio pair** (`TP=2` over 4× TB5 RDMA) with [Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark) speculative decoding, **100% stock top-8 routing (zero expert pruning)**, and a **prebuilt ARM64 release bundle ([`v3.4-single-512gb-fast`](https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4/releases/tag/v3.4-single-512gb-fast))** so you can one-shot it without installing Zig or Xcode.

**To serve it via the [OpenAI API server](#openai-api-server-stock-routing-sampling-dspark):**
- **Single 512 GB M5 Ultra**: `ergo/oneshot-ergo.sh --single --run serve` (loads all 64L + 100K context + Q4 DSpark sharing the Q8 `lm_head` in **`57.4 s`**, **`412.8 GiB`** wired, **`~99 GiB` free**, zero RDMA)
- **Dual M5 Ultra (`TP=2`)**: `ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run serve`

A complete game Ergo wrote through the server, with the prompt and the other runs for comparison, is in [`ergo/examples/alpine-line`](ergo/examples/alpine-line).

---

## v3.4 Speed Summary: Single 512 GB M5 Ultra (`--single`) & Even TP=2 (`TensorFold/Ergo-TFQ-Balanced`, Full 64 Layers, Zero Pruning, Measured 2026-12-03)

Default one-shot checkpoint: **[`TensorFold/Ergo-TFQ-Balanced`](https://huggingface.co/TensorFold/Ergo-TFQ-Balanced)** (`426.4 GiB`, 3.0 bpw PWV5/TFP5 v5 Weyl-Golden-Angle trellis) with **16-lane coalesced 1.2 TB/s `uint4` Q4_0 dense kernels (`shared` + `QKV` + `Wo` + `L0 dense`, 4.5 bpw > 3.0 bpw TFQ5, default on single-Mac; opt-out `ERGO_DENSE_Q8=1`)**, **M5 hardware NAX `64×64` Q4 prefill**, **16-lane coalesced Q4 DSpark sharing the target Q8 `lm_head` (`2.14 GiB` drafter total, `7.9–9.4 ms` draft)**, **fused single-Mac `ergo_moe_combine_local_gate_norm` (-63 barriers/step)**, **zero-barrier split-K FP16-LUT 4-simdgroup co-located TFQ5 verify kernel (`bn=1,2,3,4` register-unrolled) + fused `up->down` FWHT + fused `down->RMSNorm`**, and **100% stock top-8 routing (zero pruning)**.

### Single 512 GB M5 Ultra (`--single`) vs Even TP=2 (`512 + 256 GB`) vs `Amazon-FMR/Ergo` (MXFP4) — Same Binary, Stock Top-8 Routing

| Workload / Metric | **`Ergo-TFQ-Balanced` v3.4 (Single 512 GB Mac)** | **`Ergo-TFQ-Balanced` v3.2 (Even TP=2)** | `Amazon-FMR/Ergo` v2.0 (MXFP4 TP=2) | Notes |
|---|---:|---:|---:|---|
| **Hardware Needed** | **1× 512 GB M5 Ultra (no RDMA)** | 512 GB + 256 GB M5 Ultra (4×TB5) | 512 GB + 256 GB M5 Ultra (4×TB5) | Single Mac keeps `~99–106 GiB` free |
| **Disk Size** | **`426.4 GiB`** | **`426.4 GiB`** (**-157 GiB**) | `583 GiB` | Single Mac runs entirely off local SSD |
| **Expert Split / Wired RAM** | **`256 / 0`** (`405.7 GiB` bench / `412.8 GiB` 100K serve) | **`132 / 124`** (`222.8 / 194.4 GiB`) | `174 / 82` (`383 / 191 GiB`) | 100% stock top-8, zero expert pruning |
| **64L Cold Load Time** | **`52.5 s`** (`57.4 s` w/ 100K ctx server) | **`35.5 s` (A) / `43.3 s` (B)** | `~60–64 s` | Single Mac: zero network streaming |
| **Short-Prompt TTFT (87–96 tok)** | **`1.186–1.215 s`** (`0.472 s` warm API) | **`0.757–0.779 s`** | `0.476–0.486 s` | M5 Ultra NAX TFQ5 + NAX Q4 prefill |
| **Plain Greedy Decode (`k=8`)** | **`19.55–20.16 tok/s`** (`49.6–51.2 ms/tok`) | **`22.73–22.99 tok/s`** | `30.02 tok/s` | **86–88% of 2-Mac speed on 50% of hardware!** |
| **Rust Code (`code_nothink`), DSpark** | **`31.47 tok/s`** (`BAYES`, `86.8%` acc; `30.96` FL0.52) | **`39.29 tok/s`** (`80.9%` acc) | `47.84 tok/s` (`73.1%` acc) | **100% bit-identical** (**80.1%** of 2-Mac speed on 1 Mac!) |
| **Python CoT (`code_chat`), DSpark** | **`23.84 tok/s`** (`FL0.52`, `77.8%` acc; `23.58` BAYES) | **`28.86 tok/s`** (`2.02 tok/rnd`) | `35.04 tok/s` (`54.8%` acc) | **100% bit-identical** (**82.6%** of 2-Mac speed on 1 Mac!) |
| **Essay Prose (`prose_chat`), DSpark** | **`23.11 tok/s`** (`FL0.52`, `78.6%` acc; `23.05` BAYES_AGG) | **`30.12 tok/s`** (`78.8%` acc) | `32.78 tok/s` (`51.9%` acc) | **100% bit-identical** (**76.7%** of 2-Mac speed on 1 Mac!) |
| **DSpark 8-tok Draft / Absorb** | **`7.9–9.4 ms` / `1.0–1.3 ms`** | **`6.8–7.1 ms` / `1.0 ms`** | `7.6–9.3 ms` | Single Mac: `2.14 GiB`, 16-lane Q4, shares target Q8 `lm_head` |
| **250K Context TTFT (`144/112`)** | Up to **100K–132K** ctx on 1× 512 GB | **`501.21 s`** (`498.8 tok/s` avg) | `376.04 s` (`664.8 tok/s` avg) | `tensorfold-native` verified live at 100K ctx on 1 Mac |

### Full 64-Layer `Ergo-TFQ-Balanced` `8K → 250K` Context Sweep (`144/112` split, `chunk=4096`, Q4 TP-DSpark, Zero Pruning)

| Context | TTFT | Avg Prefill | Plain Decode | DSpark Bayes Decode | Acc / Avg | `dr` / `vf` / `ab` |
|---:|---:|---:|---:|---:|---:|---:|
| **8K** | **`12.59 s`** | **`650.5 tok/s`** | `20.35 tok/s` | `18.54 tok/s` | `42.4%`, `2.33` | `8.0 / 116.5 / 1.4 ms` |
| **32K** | **`50.66 s`** | **`646.9 tok/s`** | `19.63 tok/s` | `17.75 tok/s` | `41.2%`, `2.25` | `8.6 / 116.7 / 1.4 ms` |
| **64K** | **`104.94 s`** | **`624.5 tok/s`** | `18.72 tok/s` | `19.07 tok/s` | `47.6%`, `2.63` | `8.6 / 127.6 / 1.4 ms` |
| **128K** | `228.12 s` | `574.6 tok/s` | `17.36 tok/s` | `17.66 tok/s` | `44.9%`, `2.25` | `8.3 / 117.7 / 1.4 ms` |
| **250K** | **`501.21 s`** | `498.8 tok/s` | `15.15 tok/s` | **`20.76 tok/s`** | **`60.6%`, `3.15`** | **`8.6 / 141.5 / 1.5 ms`** |

> **Why TFQ5 decode/prefill differs from MXFP4:** `Ergo-TFQ-Balanced` shrinks the checkpoint by **157 GiB** (`426.4` vs `583 GiB`), enables a symmetric `132/124` split with `270+ GiB` free on Mac A, and loads in `36–44 s`. Because each TFQ5 weight decodes a 16-bit Weyl-Golden-Angle trellis state through a 2048-entry Gaussian LUT plus 2D FWHT-128 & Sinkhorn scaling, TFQ5 is slightly ALU/LUT-heavier per weight than MXFP4's bitwise E2M1 nibble unpack. The same binary auto-detects both checkpoints (`pw_v5_tables.bin` -> TFQ5, else MXFP4) so you can choose either with `--model-format tfq5` (default) or `--model-format mxfp4`.

---

## Champion v2.0 Speed Summary: `Amazon-FMR/Ergo` MXFP4 (Full 64 Layers, Measured 2026-12-02)

### Headline: stock routing (all 8 routed experts per token)

The recipe runs Ergo with its stock top-8 routing. These are the numbers to quote.

| Workload / Metric | v1 Baseline | **Champion v2.0 (stock top-8)** | Change vs v1 |
|---|---:|---:|---:|
| **Prefill (8K / 32K prompt)** | `647–675 tok/s` | **`1,044.1 tok/s`** | **+61%** |
| **Short-Prompt TTFT (87–96 tok)** | `0.76 s` | **`0.476–0.486 s`** | **-37%** |
| **Plain Greedy Decode (no drafter)** | `20.8 tok/s` | **`30.02 tok/s`** (`33.3 ms/tok`) | **+44%** |
| **Rust Code (`code_nothink`), DSpark** | `45.9 tok/s` | **`47.84 tok/s`** (`73.1%` acc) | +4% |
| **Python Reasoning (`code_chat`), DSpark** | `31.8 tok/s` | **`35.04 tok/s`** (`54.8%` acc) | +10% |
| **Essay Prose (`prose_chat`), DSpark** | `27.1 tok/s` | **`32.78 tok/s`** (`51.9%` acc) | +21% |
| **DSpark 8-tok Draft Latency** | `~14–27 ms` | **`7.6–8.0 ms`** | ~2x faster |
| **250K Context TTFT** | `496 s` | **`376.04 s`** | 1.32x |

> Decode rows are **255 generated tokens**, greedy, full 64 layers; every drafted token is verified by the target.

**Long tasks are slower than the 255-token rows.** One long request measured on the same build with stock routing
(a 600-token prompt asking for a complete 3D browser game):

| Run | Tokens | Speed | Drafts accepted |
|---|---:|---:|---:|
| Reasoning on, DSpark (hit the 24,000-token limit while still reasoning) | 23,999 | `18.5 tok/s` | `19.9%` |
| Reasoning block closed, DSpark (wrote the whole game) | 21,185 | `34.6 tok/s` | `48.7%` |

On long reasoning text the drafter is mostly wrong and each round costs about 131 ms to verify, so DSpark is slower
there than plain decode.

**Known gaps.** The engine has not been checked against Amazon's reference implementation. This build converts the
attention, shared-expert and output-head weights from bf16 to 8-bit when it loads them (the routed experts stay
MXFP4 as stored); that is where most of the plain-decode gain comes from, and its effect on output quality has not
been measured yet.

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

The prebuilt macOS ARM64 bundle (**[`v3.4-single-512gb-fast`](https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4/releases/tag/v3.4-single-512gb-fast)**, `9.0 MB`, SHA-256 pinned) ships `tensorfold-native` (the OpenAI API server), `tf-ergo-tp` (the benchmark driver), `ergo_shard_srv`, and `libmcdma-fabric.dylib` ready to run — **no Zig, no Xcode, no compilation required**. One binary auto-detects both `TensorFold/Ergo-TFQ-Balanced` (default) and `Amazon-FMR/Ergo` (MXFP4), and runs on either a **single 512 GB Mac Studio (`--single`)** or a **two-Mac TP=2 pair (`--peer`)**.

On the **512 GB Mac Studio**:

```bash
git clone https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4
cd keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4

# === Option A: SINGLE 512 GB M5 Ultra Mac Studio (zero second Mac, zero RDMA) ===
ergo/oneshot-ergo.sh --single                     # setup + full 64L benchmark pack (Ergo-TFQ-Balanced)
ergo/oneshot-ergo.sh --single --run serve         # setup + OpenAI API server (100K ctx, http://127.0.0.1:8040/v1)
ergo/run_single.sh bench ERGO_BENCH_PACK=1 ERGO_MAX=256   # direct benchmark runner after setup
ergo/serve_single.sh --context 100000                     # direct OpenAI API server after setup

# === Option B: TWO M5 Ultra Mac Studios (512 GB + 256 GB, even TP=2 over 4x TB5 RDMA) ===
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC               # setup + benchmark pack (even TP=2 132/124, stock top-8)
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run serve   # setup + OpenAI API server across both Macs
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run sweep   # 8K -> 250K context sweep (144/112 on TFQ5)
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run conc    # C=1..8 concurrency benchmark
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run smoke   # Fast 4-layer link & kernel check
```

Pass `--model DIR` and `--dspark DIR` if you already downloaded the Hugging Face repos (`TensorFold/Ergo-TFQ-Balanced` or `Amazon-FMR/Ergo`, plus `Amazon-FMR/Ergo-dspark`). Pass `--build` if you prefer compiling from source with Zig 0.17.0. Pass `--dry-run` to inspect every step first.

### Manual `ergo/run_pair.sh` Recipes (After One-Shot Setup)

```bash
# Ergo-TFQ-Balanced even TP=2 benchmark pack (stock top-8, zero pruning — 132/124 auto-default):
ergo/run_pair.sh tfq_even ERGO_BENCH_PACK=1 ERGO_MAX=256 \
  ERGO_DSPARK=$HOME/models/Amazon-FMR-Ergo-dspark

# Ergo-TFQ-Balanced 8K -> 250K Context Sweep (144/112 split -> 184.2 GiB wired on Mac B):
PROMPT=prose_chat.ids ergo/run_pair.sh tfq_sweep250k \
  ERGO_TP_EXPERTS=144 ERGO_CTX_SWEEP=1 ERGO_CONTEXT=251000 ERGO_SWEEP_DEC=64 \
  ERGO_DSPARK=$HOME/models/Amazon-FMR-Ergo-dspark
```

---

## OpenAI API server: stock routing, sampling, DSpark

This is the recipe to serve with. `ergo/serve_pair.sh` runs the pair behind TensorFold's native server:
`/v1/chat/completions` and `/v1/completions`, streaming, sampling, the model's chat template, reuse of the cached
prefix on a follow-up turn, and the Ergo-dspark drafter.

```bash
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run serve   # prebuilt binaries, setup, then the server
# or, once set up:
ergo/serve_pair.sh --context 100000              # http://127.0.0.1:8040/v1 on the 512 GB Mac
ergo/serve_pair.sh --context 100000 --no-dspark  # the same without the drafter
ergo/serve_pair.sh --stop
```

- **Routing** is stock: all 8 routed experts per token.
- **Sampling** defaults to the model's own settings (temperature 1.0, top-p 0.99). A sampled request that names no
  `top_k` draws among the 1,024 likeliest tokens; a draw over the whole 262,144-token vocabulary costs about 13 ms a
  token here (`ERGO_TOP_K=0` restores it).
- **Output head** runs as two 8-bit halves, one on each Mac. The 256 GB Mac sends its half's scores over the link
  after every forward, so sampling, top-k, top-p and structured output see the whole vocabulary.
  `ERGO_NO_TP_HEAD=1` keeps the head as stored on the 512 GB Mac instead (slower, see the table).
- **DSpark** runs across both Macs. It proposes up to eight tokens after the pending one, the target verifies them
  in one window, and every token of the reply is the target's own draw. `ERGO_DSPARK_FLOOR` (default 0.5) is the
  drafter confidence below which a draft is not sent to be verified.
- **Use sampling.** With greedy decoding and reasoning on, one long request repeated a paragraph until an
  80,000-token limit.

Measured on the full 64 layers (2026-12-03, 174/82 expert split, 100,000-token context; loads in about 64 s). 600
generated tokens per request, tok/s after the first token, two passes each:

| Request | Stored head, no drafter | Stored head, DSpark on one Mac | Split head, no drafter | **Split head, DSpark on both (default)** |
|---|---:|---:|---:|---:|
| Rust function, sampled (T 1.0, top-p 0.99) | 24.2 | 26.8 | 28.3 | **29.3** |
| Rust function, greedy | 24.7 | 28.6 | 28.8 | **32.5** |
| 300-word essay, sampled | 24.1 | 24.1 | 27.8 | **27.5** |
| 300-word essay, greedy | 24.4 | 25.4 | 28.5 | **33.2** |

On sampled prose the drafter adds nothing: at temperature 1.0 too few of its drafts match the model's draw.

One long request with reasoning on, sampled, default recipe: 72,214 tokens in 2,681 s (**26.9 tok/s**), 59% of 49,483
drafts accepted over 43,076 rounds, ending on the model's own stop. The game in that reply runs as generated (a
scripted run passed 20/20 gates, no console errors). The same request with the stored head and the drafter on one
Mac: 54,053 tokens at 23.7 tok/s. The replies' games are in [`ergo/examples/alpine-line`](ergo/examples/alpine-line).

**How close the 8-bit split head is to the stored head** (`ERGO_HEAD_CHECK=1`, both computed from the same hidden
rows, 3,135 positions over the four requests above): the same top token at 99.3% of positions, mean KL divergence
4.0e-4 nats (largest 8.1e-3), and where the top token differed the stored head gave the 8-bit pick almost the same
probability (3.2e-4 of probability given up per position on average). The attention and shared-expert 8-bit
conversions have not been checked this way.

Memory: about 391 GiB and 192 GiB stay wired. At 174/82 the 256 GB Mac had 44 GiB reclaimable against the memory
guard's 42 GiB floor through the long run; at 176/80 it had 48 GiB.

What the server does not do yet: it serves one request at a time and gives no logprobs. In a non-streamed reply the
reasoning is not separated from the answer (a streamed reply separates them until the end). A drafted window's rows
take other kernels than a one-row step, so a drafted greedy reply can differ from an undrafted one.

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
7. **Router tail pruning is off.** The engine can skip the weakest routed experts during decode, but that changes the model's output and is not part of this recipe (see "Experimental: router tail pruning" below).
8. **Keys-Concurrency-Patch + DFlash2 Spec-Width Taper** — request-stable KV slots, ragged per-row batch kernels, and MoE concurrency taper (`71.88 tok/s` at `C=8`).

## Experimental: router tail pruning (off by default, not recommended)

The engine can run only the strongest 4–6 of the 8 routed experts per token during decode
(`ERGO_ROUTE_MIN_K`, `ERGO_ROUTE_MAX_K`, `ERGO_ROUTE_TAU`, `ERGO_ROUTE_P`; `ergo/oneshot-ergo.sh --mode pruned`).
It is faster and it changes what the model writes:

| 255-token prompt | Stock top-8, DSpark | Pruned 4–6, DSpark |
|---|---:|---:|
| Rust code | `47.84 tok/s` | `57.90 tok/s` |
| Python reasoning | `35.04 tok/s` | `39.82 tok/s` |
| Essay prose | `32.78 tok/s` | `36.52 tok/s` |

On the long game-writing request above, the pruned setting ran at `44.9 tok/s` against `34.6` for stock, and wrote a
shorter program (14,438 tokens against 21,185) with a syntax error, a hill that rises instead of descending and a
snow surface placed away from the course. The stock run's program had smaller faults (a misnamed function, a sign
error). In the 255-token sweep the fixed 5-expert setting wrote Rust that does not compile. One request each is not a
quality benchmark, but it is enough to keep pruning out of the recipe.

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
