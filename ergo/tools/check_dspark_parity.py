import json, math, os, torch
import torch.nn.functional as F
from safetensors import safe_open

TARGET = os.environ["ERGO_MODEL"]  # the Amazon-FMR/Ergo folder
DSPARK = os.environ["ERGO_DSPARK"]  # the Amazon-FMR/Ergo-dspark folder
cfg = json.load(open(f"{DSPARK}/config.json"))
H, NH, NKV, HD, B = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["block_size"]
EPS, THETA, MASK = cfg["rms_norm_eps"], cfg["rope_theta"], cfg["dflash_config"]["mask_token_id"]

def rms_norm(x, w):
    # Qwen3RMSNorm: (x.float() * rsqrt).to(bf16) * w
    xf = x.float()
    rs = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    return (xf * rs).to(torch.bfloat16) * w.to(torch.bfloat16)

def rotate_half_qwen(x):
    x1, x2 = x[..., :HD//2], x[..., HD//2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(x, pos):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    freqs = pos[:, None].double() * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().float()[:, None, :]
    sin = emb.sin().float()[:, None, :]
    return (x.float() * cos + rotate_half_qwen(x.float()) * sin).to(torch.bfloat16)

with safe_open(f"{TARGET}/model-00001-of-00065.safetensors", framework="pt") as ft, \
     safe_open(f"{DSPARK}/model.safetensors", framework="pt") as fd:
    def D(k): return fd.get_tensor(k)
    # Zero taps for 8 context rows (matching ERGO_DSPARK_BENCH where small.taps is zeroed!)
    ctx_n = 8
    taps = torch.zeros(ctx_n, 5 * H, dtype=torch.bfloat16)
    hctx = rms_norm(F.linear(taps, D("fc.weight")), D("hidden_norm.weight"))

    # Draft block: anchor=2, pos=8..15
    ids = torch.tensor([2] + [MASK] * (B - 1), dtype=torch.long)
    resid = ft.get_tensor("tok_embeddings.weight")[ids].clone() # [B, H] fp32
    pos_ctx = torch.arange(0, ctx_n)
    pos_blk = torch.arange(ctx_n, ctx_n + B)

    for li in range(cfg["num_hidden_layers"]):
        p = f"layers.{li}."
        # Context K, V
        kc = F.linear(hctx, D(p + "self_attn.k_proj.weight")).view(ctx_n, NKV, HD)
        vc = F.linear(hctx, D(p + "self_attn.v_proj.weight")).view(ctx_n, NKV, HD)
        kc = apply_rope(rms_norm(kc, D(p + "self_attn.k_norm.weight")), pos_ctx)

        x = rms_norm(resid, D(p + "input_layernorm.weight"))
        qb = F.linear(x, D(p + "self_attn.q_proj.weight")).view(B, NH, HD)
        kb = F.linear(x, D(p + "self_attn.k_proj.weight")).view(B, NKV, HD)
        vb = F.linear(x, D(p + "self_attn.v_proj.weight")).view(B, NKV, HD)
        qb = apply_rope(rms_norm(qb, D(p + "self_attn.q_norm.weight")), pos_blk)
        kb = apply_rope(rms_norm(kb, D(p + "self_attn.k_norm.weight")), pos_blk)

        K = torch.cat([kc, kb], dim=0).repeat_interleave(NH // NKV, dim=1) # [ctx_n+B, NH, HD]
        V = torch.cat([vc, vb], dim=0).repeat_interleave(NH // NKV, dim=1)
        qt = qb.transpose(0, 1).float()
        kt = K.transpose(0, 1).float()
        vt = V.transpose(0, 1).float()
        scores = torch.matmul(qt, kt.transpose(-2, -1)) * (HD ** -0.5)
        # Causal mask: block row r sees 0 .. ctx_n + r
        mask = torch.zeros(B, ctx_n + B)
        for r in range(B):
            mask[r, ctx_n + r + 1:] = float("-inf")
        probs = F.softmax(scores + mask, dim=-1).to(torch.bfloat16).float()
        ao = torch.matmul(probs, vt).to(torch.bfloat16).transpose(0, 1).reshape(B, H)
        y = F.linear(ao, D(p + "self_attn.o_proj.weight"))
        resid = (resid + y.float()).to(torch.bfloat16).float()

        x = rms_norm(resid, D(p + "post_attention_layernorm.weight"))
        g = F.silu(F.linear(x, D(p + "mlp.gate_proj.weight")).float()).to(torch.bfloat16)
        u = F.linear(x, D(p + "mlp.up_proj.weight"))
        y = F.linear((g * u).to(torch.bfloat16), D(p + "mlp.down_proj.weight"))
        resid = (resid + y.float()).to(torch.bfloat16).float()

    x = rms_norm(resid, D("norm.weight"))
    logits = F.linear(x.float(), ft.get_tensor("output.weight").float())
    topv, topi = logits.topk(32, dim=-1)
    w1, w2 = D("markov_head.markov_w1.weight").float(), D("markov_head.markov_w2.weight").float()
    cw, cb = D("confidence_head.proj.weight")[0].float(), D("confidence_head.proj.bias")[0].float()
    prev = 2
    toks, confs = [], []
    for e in range(B):
        v1 = w1[prev]
        bias = (w2[topi[e]] * v1[None, :]).sum(-1).to(torch.bfloat16).float()
        sc = topv[e] + bias
        pick = int(topi[e, sc.argmax()].item())
        z = (x[e].float() * cw[:H]).sum() + (v1 * cw[H:]).sum() + cb
        toks.append(pick)
        confs.append(round(torch.sigmoid(z).item(), 2))
        prev = pick
    print("PyTorch Ergo-dspark toks:", toks)
    print("PyTorch Ergo-dspark conf:", confs[:4])
