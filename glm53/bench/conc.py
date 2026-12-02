"""Concurrency: N streams at once, each a different prose prompt; per-stream and total tok/s.
    URL=... MODEL=... python3 conc.py [N=4] [TOKENS=300]"""
import sys, threading, time
from common import stream
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
TOK = int(sys.argv[2]) if len(sys.argv) > 2 else 300
TOPICS = ["a lighthouse keeper who finds a map", "how tides work, for a curious teenager", "a city that moved every winter",
          "the history of bread in six paragraphs", "a dialogue between a clock and a river", "why bridges sing in the wind",
          "a detective who only works at dawn", "the first night on a new planet"]
res = [None] * N
def one(i):
    res[i] = stream([{"role": "user", "content": f"Write a long, detailed piece about {TOPICS[i % len(TOPICS)]}."}], max_tokens=TOK, temperature=0.6)
t0 = time.time()
th = [threading.Thread(target=one, args=(i,)) for i in range(N)]
[t.start() for t in th]; [t.join() for t in th]
el = time.time() - t0
toks = [r["completion_tokens"] for r in res]
print(f"C={N}: per-stream decode " + ", ".join(f"{r['decode_tps']:.1f}" for r in res) + f" tok/s; ttft " + ", ".join(f"{r['ttft']:.2f}" for r in res))
print(f"SUMMARY C={N}: {sum(toks)} tokens in {el:.1f} s wall = {sum(toks)/el:.1f} tok/s total; sum of stream rates {sum(r['decode_tps'] for r in res):.1f}")
