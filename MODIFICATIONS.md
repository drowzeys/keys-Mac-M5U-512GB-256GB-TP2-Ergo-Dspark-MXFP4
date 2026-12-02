# Modifications to TensorFold

This repository is TensorFold (https://github.com/ashhart/TensorFold, Apache-2.0) at upstream tag `v1.3.5`
(commit `02b324ae9767253d9911d753d5c835a5070eed1b`), with the changes below. Everything else is upstream's,
unchanged. Upstream's history is not included: each release of this repository is a snapshot commit.

| Release here | Upstream base | glm_ax build |
|---|---|---|
| tp2-tf-v0.1.0 (two Macs) | v1.3.5 (`02b324ae`) | tf54: the two-Mac tensor-parallel server (uneven channel split, heads split, spin exchanges inside the command buffer, rank 1 follows rank 0), drafters on the pair, remote shards |
| v0.3.1-glm53-reuse | v1.3.5 (`02b324ae`) | tf48: live prompt reuse, hybrid prompt chunks, parked-allocation reuse, 48 GiB whole-context rule; experimental two-rank tensor-parallel harness |
| v0.3.0-glm53-1m | v1.3.5 (`02b324ae`) | tf43: `max_context` 1,048,576; 8-bit KV cache (`GLM_AX_K8`); `GLM_AX_PROMPT_ROWS`; exact parallel-scan top-k; experimental `GLM_AX_BATCH` / `GLM_AX_DUAL`; untested `GLM_AX_DECODE_NAX` |
| v0.2.1-glm53-prefill | v1.3.5 (`02b324ae`) | tf39: 8192-row prompt chunks, fused gate/up/SwiGLU prompt experts; MTP default depth 2 + cut 0.7 |
| v0.2.0-glm53-prefill | v1.3.5 (`02b324ae`) | tf33: prefill changes, DFlash2/DSpark/confidence cut opt-in |
| v0.1.0-glm53-mtp | `d30325dc` (1.3.4) | tf16 |

## The `ergo` family (Amazon Ergo 1.1T MXFP4 on a 512 GB + 256 GB pair), added 2026-12-02

On top of the tree below (the two-Mac GLM-5.3 release, `tp2-tf-v0.1.0`):

| Path | What it is |
|---|---|
| `zig/src/families/ergo/*.zig` | Amazon Ergo on MXFP4 weights: config and the uneven two-rank split, weight loading (local direct I/O, or over the links from rank 0), caches, the forward pass, the Ergo-dspark drafter |
| `zig/kernels/metal/ergo/ergo.metal` | Norms, bf16 products, QK norm and rope with the cache write, attention for small windows and the sliding-window layers, routing, MXFP4 experts for 1-16 rows, the fused exchange and gate kernels |
| `zig/kernels/metal/ergo/ergo_xp.metal` | Routed MXFP4 experts for prompt chunks: a copy of `core/affine_mm.metal` (its tiles and steps) with E2M1 codes and E8M0 group scales in place of affine codes, scales and biases |
| `zig/kernels/metal/ergo/ergo_gemm.metal` | Dense bf16 products for prompt chunks on `prefill/gemm_nax.metal`, and ReLU^2 in place |
| `zig/kernels/metal/ergo/ergo_vattn.metal` | Full-context attention for 1-16 rows after `prefill/attention_nax.metal`, the keys in parallel splits |
| `zig/kernels/metal/ergo/ergo_dspark.metal` | The drafter's kernels and the target's taps |
| `zig/tests/ergo_tp.zig` | `tf-ergo-tp`: the one-Mac and two-Mac driver (prompt, greedy decode, drafted decode, benchmark pack, context sweep) |
| `ergo/` | The one-shot installer, the pair launcher, the weight server for rank 1, the memory guard, prompts, small PyTorch checks |

Changed upstream files: `zig/kernels/metal/sources.zig` (the new kernel sources), `zig/src/tensorfold.zig` (the
family's import), `zig/build/exlr8.zig` (the `tf-ergo-tp` build step). `README.md` is this recipe's.


## New files (the `glm_ax` family)

| Path | What it is |
|---|---|
| `zig/src/families/glm_ax/*.zig` | Full GLM-5.3 (`glm_moe_dsa`) on MLX affine 4-bit weights, one Mac: config, weight loading, caches, the forward pass, the draft (MTP) window logic and its confidence cut, prompt-cache snapshots, the load-limit budget, the optional residency set |
| `zig/src/families/glm_ax/dflash2.zig` | Opt-in DFlash2 drafter (`GLM_AX_DFLASH2=<dir>`), ported from TensorFold's MiniMax-M3 DFlash2 drafter |
| `zig/src/families/glm_ax/dspark.zig` | Opt-in DSpark drafter (`GLM_AX_DSPARK=<dir>`) |
| `zig/src/native/glm_ax.zig` | The family's entry point for TensorFold's native server (lane host) |
| `zig/kernels/metal/glm_ax/glm_ax.metal` | Norms, MLA in latent space over each row's key list, the DSA indexer, fused absorb + rope for decode rows |
| `zig/kernels/metal/glm_ax/glm_ax_sparse.metal` | Sparse MLA and the DSA indexer on the M5 tensor units, and the split/combine decode path |
| `zig/kernels/metal/glm_ax/glm_ax_mpp.metal` | Prompt-chunk sparse MLA with MetalPerformancePrimitives cooperative tensors (default since v0.2.0; `GLM_AX_NO_MPP=1` falls back to `glm_ax_sparse.metal`) |
| `zig/kernels/metal/glm_ax/glm_ax_moe.metal` | Fused decode MoE (opt-in, `GLM_AX_MOE_FUSED=1`) |
| `zig/kernels/metal/glm_ax/glm_ax_dflash2.metal` | The DFlash2 and DSpark drafters' kernels and the target's taps for them |
| `zig/tests/glm_ax_run.zig` | `tf-glm-ax-run`: the model without the server (prompt, greedy reply, timings, layer probes) |
| `zig/tests/glm_ax_kcheck.zig` | `tf-glm-ax-kcheck`: attention kernels on synthetic keys |
| `zig/tests/glm_ax_drawcheck.zig` | `tf-glm-ax-drawcheck`: the bounded sampler against the general one, CPU only |
| `glm53/bench/` | The client-side benchmark scripts used for the numbers in README.md |
| `glm53/tools/merge_mtp_head.py` | Builds the model folder with the MTP head next to the 4-bit pack (symlinks, no copy) |
| `oneshot.sh` | One-shot setup and start script for macOS (checks, binary download with SHA-256, weights, MTP merge, server presets) |
| `README.md`, `MODIFICATIONS.md` | This repository's documentation |

### Where the code comes from

- The glm_ax Metal kernels were written by this repository's author, derived from TensorFold's own GLM-5.3-Flash
  kernels: `zig/kernels/metal/glm_sparse_nax.metal` (sparse MLA on the tensor units, 512-wide keys; extended here
  with the 64-wide rope part to 576-wide keys) and `zig/kernels/metal/glm_index_nax.metal` (the DSA indexer's M5
  kernel), including their split and combine decode path. They use TensorFold's `nax.h` helpers, and the forward
  pass uses TensorFold's core `row_projection`, `affine_mm` and `moe_route` code and the step5 family's glue
  kernels.
- `glm_ax_mpp.metal` contains code adapted from **Splash** (https://github.com/incoai/splash, commit `d23cfa1f`,
  Apache-2.0): `runtime/metal/kernels/shared/listed_attention.metal`, `attention_bf16_listed_kv1_g64`. That kernel
  ports the method of **oMLX** 0.8.0rc1's tensor-unit sparse MLA attention (https://github.com/jundot/omlx,
  `omlx/patches/glm_moe_dsa/sparse_mla_nax.py`, Apache-2.0). Here it was changed to read glm_ax's 576-wide cache
  rows in place through each row's key list; the file's header names both sources.
- The DFlash2 and DSpark drafter ports reuse TensorFold's MiniMax-M3 drafter kernels and `lanes.drafter` contract.
  The DFlash2 drafter follows the semantics of SGLang's `DFlash2DraftModel` (Apache-2.0); the DSpark drafter
  follows RedHat AI's speculators (`DSparkDraftModel`) and vLLM's `qwen3_dspark` / dspark speculator code (both
  Apache-2.0). Those projects were read for semantics only; no source text from them is included.
- The prompt's routed experts use TensorFold's core `affine_mm.gatherGlu` (fused gate/up/SwiGLU), as upstream's
  GLM-5.3-Flash family does. An opt-in path (`GLM_AX_GROUPS=1`) reuses that family's `glm/mm_groups.zig`
  column-group kernels; it is experimental and currently gives wrong output with glm_ax.
- The model's math (MLA with weight absorption, the DSA indexer, sigmoid routing with the correction bias, the MTP
  block) follows the published GLM-5.3 architecture.

## Changes in v0.3.0 (tf43 against v0.2.1's tf39)

All in glm_ax files (`config.zig`, `model.zig`, `state.zig`, `forward.zig`, `backend.zig`, `snapshot.zig`,
`dspark.zig`, `native/glm_ax.zig`, `glm_ax.metal`, `glm_ax_sparse.metal`, `glm_ax_mpp.metal`, `tests/glm_ax_run.zig`);
no upstream file changed since v0.2.0.

- `config.max_context` 262,144 -> 1,048,576 (the checkpoint's `max_position_embeddings`; no rope scaling).
- 8-bit KV cache, opt-in `GLM_AX_K8=1` (`lat` / `idx` for one cache only): the MLA latent cache as 576 int8 codes +
  9 half scales a row (8 x 64 latent groups + 1 group for the 64 roped dims, quantised after the rope), the indexer
  keys as 128 int8 codes + 2 half scales; the decode, prompt (`glm_ax_mpp.metal`) and indexer kernels read it.
- `GLM_AX_PROMPT_ROWS` (1024-8192, default 8192) sets the prompt chunk and its scratch.
- The DSA indexer's top-k is an exact parallel scan (bit-identical output, measured 17% faster at 78k).
- Experimental: `GLM_AX_BATCH=1` (batched verify of several streams), `GLM_AX_DUAL=1` (per-stream choice between
  DSpark and MTP drafts). Untested: `GLM_AX_DECODE_NAX=1`.
- Prompt-cache snapshots size themselves from the cache's row bytes (bf16 or 8-bit); `dspark.zig` gains the
  `GLM_AX_DUAL` per-stream mode. No third-party code was added in v0.3.0.

## Changed upstream files

| Path | Change |
|---|---|
| `zig/src/tensorfold.zig` | exports `glm_ax` |
| `zig/kernels/metal/sources.zig` | embeds the five glm_ax Metal sources |
| `zig/src/native/metal.zig` | `glm_moe_dsa` also accepts `mlx-q4g64`; an MLX-format GLM-5.3 folder opens with `glm_ax`, an exlr8 one still opens with upstream's `glm_dsa`; `metal4 = true` compiles the Metal 4 queue into the wrapper (glm_ax uses it only with `GLM_AX_METAL4=1`, other families keep Metal 3) |
| `zig/src/metal/metal4.zig` | opt-in diagnostics (`TF_METAL4_STATS=1`), and the queue's wait polls the shared event every 20 us for up to `TF_METAL4_POLL_MS` (default 200) before its blocking wait |
| `zig/build/exlr8.zig` | adds the `tf-glm-ax-run`, `tf-glm-ax-kcheck` and `tf-glm-ax-drawcheck` build steps |
| `zig/src/families/glm_dsa/kernels.zig` | the DSA indexer's blocked scan scores 256 keys a threadgroup (128 threads x 2 keys), so it now dispatches `last_pos / 256 + 1` threadgroups instead of `last_pos / 512 + 1` |
| `README.md` -> `README-TensorFold.md` | upstream's README, unchanged, under a new name |
| `zig/build/release_version.zig`, `.github/workflows/app.yml` | point at `README-TensorFold.md` instead of `README.md` |
| `NOTICE` | a section at the top describing this copy and its credits |

## v0.3.1 (glm_ax)

- Live reuse: a finished stream's caches stay allocated for a follow-up whose prompt shares their prefix (the next turn
  of a conversation), with no copy; the prompt pass starts at the shared prefix. GLM_AX_LIVE_REUSE=0 turns it off.
- Hybrid prompt chunks: prompts of 65,536 tokens or more run in 8192-row chunks, the last partial chunk in 1024-row
  pieces (GLM_AX_TAIL_ROWS, GLM_AX_TAIL_FROM), identically on every run, so a follow-up reuses its prefix to within a
  piece and stays bit-identical to the same prompt run fresh.
- A short request after a long stream takes over the kept allocation instead of freeing and allocating a cache.
- A stream gets a whole-context cache only when the machine keeps 48 GiB reclaimable after it; otherwise prompt +
  reply. The choice is logged at startup and for each stream.
- Opt-in, not yet measured: GLM_AX_STEPS=1 (one prompt chunk per call, with shortest-remaining-first ordering).
- Experimental, not used by the server presets: `glm_ax/tp.zig` and `tests/glm_ax_tp.zig` (`tf-glm-ax-tp` build
  step, registered in `zig/build/exlr8.zig`): a tensor-parallel milestone that splits the FFN over two ranks in one
  process through an in-process pair (`GLM_AX_TP_RANKS=2`), checking both ranks hold the same bits.
- tf48 against tf43 changes only glm_ax files and `zig/build/exlr8.zig` (the new build step); no third-party code.

## tp2-tf-v0.1.0 (glm_ax tf54: tensor parallel over two Macs)

New files:

| Path | What it is |
|---|---|
| `zig/src/families/glm_ax/tp_mcdma.zig` | the pair's link over [MCDMA](https://github.com/ashhart/MCDMA)'s fabric library (loaded at run time from the settings file's `library`), with the exchange buffers the GPU kernels read |
| `zig/src/families/glm_ax/tp_serve.zig` | the two-Mac server: rank 0 runs TensorFold's lane core and tells rank 1 of every forward, MTP pass, cache copy and hidden-row copy; rank 1 follows |
| `zig/kernels/metal/glm_ax/glm_ax_tp.metal` | the partial sums' exchange (a spin-wait inside the command buffer on a system-coherent flag), each rank's 32 attention heads and their merge, the indexer's candidates |
| `zig/src/families/glm_ax/tandem.zig`, `zig/tests/glm_ax_tandem.zig` | experimental: layer blocks on two ranks in one process (not used by the server) |
| `zig/tests/gemm_bench.zig` | `tf-gemm-bench`: the prompt's product shapes on synthetic data |
| `tp2-tf/oneshot-tp2-tf.sh`, `tp2-tf/build_bundle.sh` | the two-Mac one-shot and the script that builds its release bundle |
| `tp2-tf/shard_srv.c` | serves the model folder's files to rank 1 over the Thunderbolt links (TCP on the link-local addresses) |
| `tp2-tf/memguard.py` | stops a rank when its Mac runs short of reclaimable memory |
| `glm53/bench/conc.py`, `glm53/bench/quality.py` | several streams at once; one server's replies and logprobs against another's |

Changes in glm_ax files (`forward.zig`, `model.zig`, `state.zig`, `backend.zig`, `weights.zig`, `residency.zig`,
`snapshot.zig`, `config.zig`, `tp.zig`, `native/glm_ax.zig`, `glm_ax.metal`, `glm_ax_sparse.metal`,
`glm_ax_mpp.metal`, `tests/glm_ax_run.zig`, `tests/glm_ax_tp.zig`):

- `GLM_AX_TP_RANKS=2` with `GLM_AX_TP_SETTINGS=<json>` and `GLM_AX_TP_RANK=0|1`: every expert's and dense MLP's
  intermediate channels are split between the ranks (`GLM_AX_TP_CHANNELS`, rank 0's share of 2048; 1152 measured),
  `GLM_AX_TP_HEADS=1` gives each rank 32 of the 64 attention heads from `q_b` on, `GLM_AX_TP_KV=replicated` keeps
  the caches whole on both ranks. The ranks' fp32 partials are added in rank order on both; prompt chunks send
  bf16 partials (`GLM_AX_TP_FP32=1` sends fp32). `GLM_AX_TP_CACHE_GB` caps rank 0's cache budget to what rank 1
  can mirror.
- The residency set is the default under tensor parallel when exchanges spin (no slow first chunk after idle).
- Drafters (`GLM_AX_DSPARK`, `GLM_AX_DFLASH2`, `GLM_AX_DUAL`) load on rank 0 under tensor parallel: their taps are
  read from the summed residual there.
- Timing tools: `GLM_AX_SKIP_STAGES`, `GLM_NO_EOS`, `GLM_AX_TRACE` prompt-chunk lines.

Changed upstream files:

| Path | Change |
|---|---|
| `zig/src/core/checkpoint_metal.zig` | `GLM_AX_REMOTE_SHARDS=<local>@<remote>:<port>,...`: a rank reads its tensors' bytes from another Mac's `shard_srv` over up to eight links instead of local files |
| `zig/src/core/lane_host_srpt.zig` | `carry`: prompt steps that add no rows count toward the next step's fill rate (for `GLM_AX_STEPS`) |
| `zig/build/exlr8.zig` | adds the `tf-gemm-bench` and `tf-glm-ax-tandem` build steps |
| `zig/kernels/metal/sources.zig` | embeds `glm_ax_tp.metal` |

Where the code comes from: all of it was written for this repository. The spin-wait's memory ordering (reads of
the link's flag and the peer's part as `volatile coherent(system) device` behind a system-scope
`atomic_thread_fence`) follows the way MLX's `fence.metal` waits on a shared flag
([MLX](https://github.com/ml-explore/mlx), MIT; method only, no source text). The release bundle carries
`libmcdma-fabric.dylib` built unmodified from [ashhart/MCDMA](https://github.com/ashhart/MCDMA) (Apache-2.0,
commit `c07ca4e28ed129f56c26ae25233b5063495b59f3`) with its licence. Tensor parallelism after Megatron-LM
(Shoeybi et al., 2019).
