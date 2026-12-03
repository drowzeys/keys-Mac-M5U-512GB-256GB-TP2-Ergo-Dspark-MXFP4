# Alpine Line: one prompt, six runs

`prompt.txt` asks for a complete 3D downhill slalom game in one HTML file. Every file here is what Amazon Ergo 1.1T
(MXFP4) wrote on the 512 GB + 256 GB M5 Ultra pair on 2026-12-02 and 2026-12-03, one run each. Open an `.html` file
in a browser to play it (it loads Three.js from a CDN).

**The run to look at is [`alpine-line.html`](alpine-line.html)**: reasoning on, sampling at the model's own settings
(temperature 1.0, top-p 0.99), stock routing, through the OpenAI server. It runs as generated, with no edits.

![alpine-line.html](alpine-line.png)

The run from the server as it ships now, [`split-head-dspark-sampled.html`](split-head-dspark-sampled.html), also
runs as generated:

![split-head-dspark-sampled.html](split-head-dspark-sampled.png)

| File | How it was run | Tokens, speed | As generated |
|---|---|---|---|
| `alpine-line.html` | Server, reasoning on, sampled, stock routing, no drafter | 71,142 in 4,062 s (17.5 tok/s) | Runs. A scripted run passed 20/20 gates with no penalty in 1:05.16; no console errors. |
| `split-head-dspark-sampled.html` | Server as it ships now: split 8-bit head, DSpark on both Macs, reasoning on, sampled (top-k 1,024), stock routing | 72,214 in 2,681 s (26.9 tok/s); 59% of drafts accepted | Runs. A scripted run passed 20/20 gates with two tumbles (it never jumps) in 1:26.97; no console errors. |
| `dspark-sampled-as-generated.html` | Server with the stored head and DSpark on one Mac, reasoning on, sampled (top-k 1,024), stock routing | 54,053 in 2,284 s (23.7 tok/s); 55% of drafts accepted | Does not load: one helper function is declared twice. Renaming the second lets the page load without errors. |
| `greedy-no-reasoning-as-generated.html` | Test driver, greedy, reasoning block closed, stock routing, DSpark | 21,185 in 612 s (34.6 tok/s) | Crashes on load (a misnamed function); then the skier never moves (a slope sign). `greedy-no-reasoning-2-fixes.html` has those two lines fixed and plays; its snow surface ends before the finish. |
| `pruned-routing-as-generated.html` | As above with router tail pruning (4–6 of 8 experts) | 14,438 in 322 s (44.9 tok/s) | Does not load (a dropped `*`). `pruned-routing-1-fix.html` plays, with a hill that rises, the snow surface placed away from the course and a much shorter run. |
| (no file) | Test driver, greedy, reasoning on, stock routing | 79,999 in 3,184 s (25.1 tok/s) | No game: the model repeated one planning paragraph 727 times until the limit. |

What these runs suggest, one sample each, so not a benchmark:

- Use sampling. Greedy decoding with reasoning on looped; with reasoning skipped it wrote a game with bugs.
- Keep stock routing. The pruned run was faster and its game was plainly worse.
- A sampled run can still contain a bug: of the three sampled runs, one declared a function twice. Every token of a drafted reply is still the target model's own draw.

The scripted runs press the arrow keys toward each next gate through a debug hook added to a copy of the page; the
files here do not contain the hook. Recordings of four of the runs are attached to the
[`examples-alpine-line`](https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4/releases/tag/examples-alpine-line) release.
