# Amazon Ergo 1.1T (MXFP4) + Ergo-dspark on two M5 Ultra Mac Studios

**512 GB + 256 GB, tensor parallel across both (uneven split), TensorFold engine, four Thunderbolt 5 RDMA links.**

[Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a 1.1-trillion-parameter mixture-of-experts model
(64 layers, 256 experts a layer, 8 routed per token, about 55 B parameters active per token) published as MXFP4
weights, 583 GB on disk. It does not fit on one Mac. This recipe runs the unmodified weights on a 512 GB and a
256 GB M5 Ultra Mac Studio together, with the [Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark) drafter
for speculative decoding. The 256 GB Mac keeps **no weights on disk**: it reads its share from the 512 GB Mac over
the Thunderbolt links at each start (about 60 s).

> **What this is, and is not.** It is the engine (a new `ergo` model family inside a copy of
> [TensorFold](https://github.com/ashhart/TensorFold)), a benchmark driver (`tf-ergo-tp`), a launcher for the pair and
> a one-shot installer. It is **not yet an API server**: there is no OpenAI endpoint, sampling is greedy only, and
> one stream runs at a time. Every number below is from the full 64-layer model on the pair, measured 2026-12-02.

## Speed

| | Result |
|---|---|
| Prompt speed, 4.8k-token document | **647 tok/s** (first token after 7.4 s) |
| First token, ~90-token chat prompt | **0.76 s** |
| Decode, plain greedy | **20.8 tok/s** |
| Decode with Ergo-dspark (block 8): Rust code, no thinking | **45.9 tok/s** (4.8 tokens a round, 88% of drafts accepted) |
| Decode with Ergo-dspark: code with thinking | **31.8 tok/s** |
| Decode with Ergo-dspark: prose essay | **27.1 tok/s** |
| Load | 43 s (512 GB Mac, local disk), 59 s (256 GB Mac, over the links) |

Decode numbers are 255 generated tokens each, greedy, from `--run pack`. Drafts only propose: every token is checked
by the full model, so drafted output is the full model's own greedy choice at each step.

### Context sweep, 8K to 250K

| Context | First token | Prompt speed (average over the prompt) | Plain decode | Ergo-dspark decode |
|---|---|---|---|---|
| 8K | 12.2 s | 675 tok/s | 20.0 tok/s | 52.2 tok/s |
| 32K | 48.6 s | 674 | 19.4 | 42.0 |
| 65K | 101 s | 652 | 18.5 | 45.8 |
| 131K | 222 s | 591 | 16.7 | 23.3 |
| 250K | 496 s | 504 | 14.3 | 42.0 |

From `--run sweep` (180 experts on the 512 GB Mac, 256,000-token cache).

One prompt is filled to each depth in 1,024-token chunks, then 64 tokens are generated plainly and 64 with drafts.
The filler is a single essay prompt repeated, so the drafter's job is easier than on real text and each decode
figure is a short sample: read the DSpark column as an upper range, and the table above for ordinary prompts.

### How the pair is divided

| | 512 GB Mac (rank 0) | 256 GB Mac (rank 1) |
|---|---|---|
| Routed experts (MXFP4), of 256 a layer | 176 | 80 |
| Shared expert (bf16) | | all |
| Attention heads, of 64 (key/value groups, of 8) | 32 (4) | 32 (4) |
| Embedding, output head, drafter | all | |
| Memory wired | 398 GiB | 194 GiB |

Both Macs compute every layer at once and exchange partial sums twice a layer (128 exchanges a token, median about
12 µs each on four cables). For the 250K context the 512 GB Mac takes 180 experts (414 GiB wired), which leaves the
smaller Mac room for its share of the cache.

## Install and run (one shot)

On the 512 GB Mac:

```bash
git clone https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4
cd keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC                 # checks, links, library, models, build, a 4-layer check
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run pack      # the decode table above (~4 min)
ergo/oneshot-ergo.sh --peer USER@SECOND_MAC --run sweep     # the context sweep (~12 min)
```

`--model DIR` and `--dspark DIR` point at existing downloads; without them the script fetches both with `hf download`
(583 GB and about 6 GB, onto the 512 GB Mac only). `--dry-run` prints every step without doing it.

What the script does: checks both Macs, finds which Thunderbolt port is cabled to which, fetches the link library
(SHA-256 pinned) and copies it to the second Mac, fetches the models if missing, builds `tf-ergo-tp`, writes
`ergo/pair.conf`, and runs the chosen benchmark with each rank under a memory guard.

### Before you start

The script checks these and stops with instructions; it **never uses sudo**.

- Two M5 Ultra Mac Studios, 512 GB and 256 GB, macOS 27.2.1 or later, joined by Thunderbolt 5 cables (measured with
  four).
- RDMA over Thunderbolt enabled on both (`rdma_ctl enable`, from macOS Recovery).
- GPU wired limits raised by you: `sudo sysctl iogpu.wired_limit_mb=500000` on the 512 GB Mac and `=249000` on the
  256 GB Mac (they reset at reboot). With other large programs open, macOS can stall or restart at these limits:
  quit them first.
- ssh from the 512 GB Mac to the 256 GB Mac without a password.
- Zig 0.17.0 on the 512 GB Mac. About 620 GB of free disk there if the models are to be downloaded.

### Running things yourself

After the one shot, `ergo/run_pair.sh TAG NAME=VALUE ...` starts one run on both Macs (see its header):

```bash
PROMPT=doc_sum.ids ergo/run_pair.sh doc ERGO_MAX=200                       # a 4.8k-token document, then 200 tokens
ergo/run_pair.sh pack ERGO_BENCH_PACK=1 ERGO_MAX=256 ERGO_DSPARK=$DSPARK   # plain and drafted decode
```

Prompts are files of token ids in `ergo/prompts`; make your own with the model's tokenizer and chat template.
Logs land in `run/`. Useful settings: `ERGO_CONTEXT` (cache size in tokens, default 8192), `ERGO_CHUNK` (prompt
chunk, up to 1024), `ERGO_TP_EXPERTS` (the split), `ERGO_PROF=1` (time per stage of each prompt chunk),
`ERGO_OLD_MM=1` / `ERGO_OLD_ATTN=1` / `ERGO_VATTN_MIN=0` (the earlier kernels, for comparison).

## What is in the engine

`zig/src/families/ergo/`, `zig/kernels/metal/ergo/` and `zig/tests/ergo_tp.zig` are new; the rest of the tree is the
engine this builds on (see [MODIFICATIONS.md](MODIFICATIONS.md)).

- **MXFP4 read as stored.** E2M1 codes with one E8M0 power-of-two scale per 32 weights; nothing is converted.
- **Prompt chunks on the M5 tensor units.** Routed experts run on a copy of the engine's affine tensor-unit kernel
  specialised for MXFP4 (exact codes in the matrix units, each group's fp32 sum times its scale); dense bf16
  products and the full-context attention layers run on the engine's `gemm_nax` and `attention_nax`. Against the
  first version's kernels this took the prompt speed from 236 to 647 tok/s on the full model.
- **Long-context decode and verify.** The 16 full-context layers score all rows of a draft window together, with
  the context split across parallel groups (`ergo_verify_attn`), from 4K tokens of context on. At 131K this took
  drafted decode from 12.3 to 23.3 tok/s and plain decode from 15.1 to 16.8.
- **Sliding-window cache sized for chunks.** The 48 local layers see 512 positions. Their cache now keeps the
  window behind a whole chunk; with exactly 512 slots, any chunk longer than one token overwrote keys its own
  earlier rows still needed (prompt results were 37% off the token-by-token path after four layers, now 0.4%).
- **Start-up memory.** Weights are read with page-aligned direct I/O so the file cache stays empty, and the pair's
  link buffer joins the single memory-pinning step (the first GPU call went from 59 s to 0.01 s).

## What has and has not been checked

- The two ranks' residuals are compared bit for bit at the end of every prompt (the driver prints the result).
- Chunked prompts against the token-by-token path: 0.4% relative difference on the last row after 4 layers, with
  a 0.2% floor between two reference runs; differences are rounding in bf16 intermediates and occasional expert
  routing flips, and grow with depth as in any bf16 pipeline.
- A real 4.8k-token document is summarised accurately by the full model on the pair.
- **Not done:** a comparison of the full model's logits against Amazon's reference implementation (it needs more
  memory than either Mac has); only small per-layer checks against a PyTorch re-implementation exist
  (`ergo/tools/`). Sampling, several streams, an API server and prompt-cache reuse are not written.
- Tried and not adopted: moving attention heads to the 512 GB Mac (plain decode 48.1 ms a token at 4 of 8 groups,
  50.6 at 5, 53.5 at 6).
- At the 250K context the 256 GB Mac runs about 4 GiB above its memory guard (46 GiB reclaimable, guard 42); with
  178 experts on the 512 GB Mac the guard stops it. The drafted figure at 131K is from a 64-token sample with 38% of
  drafts accepted, against 75-87% at the other depths.

## Credits and licences

- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart (Apache-2.0): the engine. This repository is
  a modified copy of it; upstream's README is [README-TensorFold.md](README-TensorFold.md), and
  [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSES/](LICENSES) carry its notices.
- **[MCDMA](https://github.com/ashhart/MCDMA)** by Ash Hart (Apache-2.0): RDMA over Thunderbolt between the Macs.
  The one shot fetches the library build published with this pair's
  [GLM-5.3 recipe](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit).
- **[Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo)** and **[Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark)**
  by Amazon: the model and its drafter, under the Amazon Ergo Open-Weights License (read it and its Acceptable Use
  Policy before use). No weights are included here.
- **[MLX](https://github.com/ml-explore/mlx)** (MIT): the tensor-unit GEMM and attention kernels in the engine
  follow MLX's arithmetic.
- The first version of the `ergo` family was written with Google Gemini; the kernel rework, fixes and measurements
  with Anthropic Claude.

The code here is Apache-2.0 ([LICENSE](LICENSE)). The folders `glm53/`, `tp2/`, `tp2-tf/` and `oneshot.sh` come from
the GLM-5.3 recipe this tree was copied from and are not used by the Ergo recipe.
