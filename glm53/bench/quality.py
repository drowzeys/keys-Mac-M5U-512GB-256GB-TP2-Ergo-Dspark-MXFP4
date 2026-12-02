"""Quality check: the same requests on two servers (one Mac against two Macs), compared.

    URL=... MODEL=... python3 quality.py collect OUT.json
    python3 quality.py compare ONE.json TWO.json

collect: (a) the model's own probability of each token of two fixed texts (prompt_logprobs: no sampling, no drift),
(b) 24 greedy chat tasks with a known answer, 160 tokens, with each reply token's top-5 logprobs.
compare: perplexity of each text on both, the mean and worst per-token logprob gap, answers right on each, how many
replies are token-identical, where the others first differ and how sure the model was there.
"""
import json
import math
import os
import sys
import urllib.request

from common import URL, MODEL, KEY

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEXTS = {"prose": ("README.md", 6000), "code": ("zig/src/families/glm_ax/tp.zig", 6000)}
TASKS = [
    ("What is 17 * 23? Reply with the number only.", "391"),
    ("What is 1234 + 8766? Reply with the number only.", "10000"),
    ("What is 144 divided by 12? Reply with the number only.", "12"),
    ("What is 2 to the power of 16? Reply with the number only.", "65536"),
    ("What is the remainder of 1000 divided by 7? Reply with the number only.", "6"),
    ("What is the capital of Australia? One word.", "Canberra"),
    ("What is the chemical symbol for gold? Reply with the symbol only.", "Au"),
    ("Who wrote the play Hamlet? Reply with the name only.", "Shakespeare"),
    ("How many sides does a hexagon have? Reply with the number only.", "6"),
    ("What is the largest planet in the Solar System? One word.", "Jupiter"),
    ("In which year did the Second World War end? Reply with the year only.", "1945"),
    ("What is the boiling point of water at sea level in degrees Celsius? Number only.", "100"),
    ("What does this Python print? print(sum(range(1, 11)))  Reply with the output only.", "55"),
    ("What does this Python print? print(len('tensor') * 3)  Reply with the output only.", "18"),
    ("What does this Python print? print(sorted([3, 1, 2])[-1])  Reply with the output only.", "3"),
    ("What does this Python print? print('abc'[::-1])  Reply with the output only.", "cba"),
    ("What does this Python print? print(7 // 2, 7 % 2)  Reply with the output only.", "3 1"),
    ("Spell the word 'parallel' backwards. Reply with the result only.", "lellarap"),
    ("Tom has 3 apples, buys 5 more, then gives away 2. How many does he have? Number only.", "6"),
    ("A train travels 60 km in 45 minutes. What is its speed in km/h? Number only.", "80"),
    ("What is the next number: 2, 6, 12, 20, 30, ? Reply with the number only.", "42"),
    ("Translate to French: 'good morning'. Reply with the translation only.", "onjour"),
    ("What is the square root of 289? Reply with the number only.", "17"),
    ("Write a Python function named add that returns the sum of two arguments. Code only.", "def add("),
    # long replies, not scored: for the per-token probability comparison
    ("Explain in about 150 words how a suspension bridge carries its load.", None),
    ("Write a short story of about 150 words about a lighthouse keeper who finds a message in a bottle.", None),
    ("Write a Python class for a fixed-size ring buffer with push, pop and __len__, with docstrings.", None),
    ("Describe the water cycle step by step in about 150 words.", None),
    ("Write a Zig function that reverses a slice of u8 in place, and a short test for it.", None),
    ("Give five practical tips for writing clear technical documentation, one sentence each.", None),
]


def post(path, body, timeout=900):
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), h)
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def collect(out):
    res = {"texts": {}, "tasks": []}
    for name, (rel, n) in TEXTS.items():
        text = open(os.path.join(ROOT, rel)).read()[:n]
        try:
            d = post("/v1/completions", dict(model=MODEL, prompt=text, max_tokens=1, temperature=0.0, prompt_logprobs=1))
            pl = d["choices"][0]["prompt_logprobs"]
            if name == "prose":
                print("sample entry:", json.dumps(pl[1])[:300], flush=True)
            lps = []
            for e in pl:
                if not e:
                    continue
                first = next(iter(e.values()))  # the prompt's own token is listed first
                lps.append(first["logprob"])
            res["texts"][name] = lps
            print(f"{name}: {len(lps)} tokens, perplexity {math.exp(-sum(lps) / len(lps)):.4f}", flush=True)
        except Exception as ex:
            print(f"{name}: prompt_logprobs failed: {ex}", flush=True)
    right = 0
    for q, want in TASKS:
        d = post("/v1/chat/completions", dict(model=MODEL, messages=[{"role": "user", "content": q}], max_tokens=260 if want is None else 160,
                                              temperature=0.0, logprobs=True, top_logprobs=5))
        c = d["choices"][0]
        text = c["message"].get("content") or ""
        lp = c.get("logprobs") or {}
        ents = (lp.get("reasoning_content") or []) + (lp.get("content") or [])
        ok = want is None or want.lower() in text.lower()
        right += ok and want is not None
        res["tasks"].append(dict(q=q, want=want, text=text, ok=ok,
                                 toks=[(e["token"], e["logprob"], [(a["token"], a["logprob"]) for a in e.get("top_logprobs", [])]) for e in ents]))
        print(f"{'ok ' if ok else 'BAD'} {q[:50]!r} -> {text[:60]!r}", flush=True)
    print(f"tasks right: {right}/{sum(1 for t in TASKS if t[1] is not None)}")
    json.dump(res, open(out, "w"))


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    for name in A["texts"]:
        x, y = A["texts"][name], B["texts"].get(name)
        if not y or len(x) != len(y):
            print(f"{name}: not comparable")
            continue
        gaps = [abs(p - q) for p, q in zip(x, y)]
        print(f"{name}: {len(x)} tokens, perplexity {math.exp(-sum(x)/len(x)):.4f} vs {math.exp(-sum(y)/len(y)):.4f}; "
              f"per-token logprob gap mean {sum(gaps)/len(gaps):.4f}, median {sorted(gaps)[len(gaps)//2]:.4f}, max {max(gaps):.3f}")
    ra = sum(t["ok"] for t in A["tasks"] if t["want"])
    rb = sum(t["ok"] for t in B["tasks"] if t["want"])
    same = 0
    firstgap = []
    pre = []  # logprob gaps over each pair's common token prefix (same context on both servers)
    ntok = 0
    for ta, tb in zip(A["tasks"], B["tasks"]):
        ia = [t[0] for t in ta["toks"]]
        ib = [t[0] for t in tb["toks"]]
        if ta["toks"] and tb["toks"]:
            firstgap.append(abs(ta["toks"][0][1] - tb["toks"][0][1]))
        k = 0
        while k < min(len(ia), len(ib)) and ia[k] == ib[k]:
            k += 1
        ntok += min(len(ia), len(ib))
        pre += [abs(ta["toks"][j][1] - tb["toks"][j][1]) for j in range(k)]
        if ia == ib and ta["text"] == tb["text"]:
            same += 1
            continue
        if k < min(len(ia), len(ib)):
            ea, eb = ta["toks"][k], tb["toks"][k]
            top = ea[2]
            margin = (top[0][1] - top[1][1]) if len(top) > 1 else float("nan")
            print(f"  differs at token {k}: {ea[0]!r} vs {eb[0]!r} (first server's top-2 margin {margin:.3f} nats; right: {ta['ok']} {tb['ok']}) {ta['q'][:40]!r}")
        else:
            print(f"  one reply is a prefix of the other ({len(ia)} vs {len(ib)} tokens) {ta['q'][:40]!r}")
    n = len(A["tasks"])
    ns = sum(1 for t in A["tasks"] if t["want"])
    print(f"tasks right: {ra}/{ns} vs {rb}/{ns}; replies token-identical (thinking included): {same}/{n}")
    if pre:
        pre.sort()
        print(f"tokens in a common prefix: {len(pre)} of {ntok}; their logprob gap: mean {sum(pre)/len(pre):.4f}, median {pre[len(pre)//2]:.4f}, p99 {pre[int(len(pre)*0.99)]:.4f}, max {pre[-1]:.4f}")
    if firstgap:
        print(f"first reply token logprob gap: mean {sum(firstgap)/len(firstgap):.4f}, max {max(firstgap):.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])
