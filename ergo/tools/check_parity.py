import json, math, os, struct, numpy as np, torch
import torch.nn.functional as F
from safetensors import safe_open

MODEL = os.environ["ERGO_MODEL"]  # the Amazon-FMR/Ergo folder
cfg = json.load(open(f"{MODEL}/config.json"))
ids = [2, 100, 200, 300, 400, 500, 600, 700]
H = cfg["hidden_size"]
NH = cfg["num_attention_heads"]
NKV = cfg["num_key_value_heads"]
HD = cfg["head_dim"]
EPS = cfg["rms_norm_eps"]
RSCALE = cfg["moe_routed_scaling_factor"]
THETA = cfg["rope_theta"]
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)

def rms_norm(x, w):
    out = F.rms_norm(x.float(), (x.shape[-1],), w.float(), EPS)
    return out.to(x.dtype)

def rotate_half(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)

def apply_rope(q, k, pos):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    freqs = pos[:, None].double() * inv[None, :]
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    cos = emb.cos().float()[:, None, :]
    sin = emb.sin().float()[:, None, :]
    qf = q.float() * cos + rotate_half(q.float()) * sin
    kf = k.float() * cos + rotate_half(k.float()) * sin
    return qf.to(q.dtype), kf.to(k.dtype)

def res_gate(branch, resid, w):
    wf = w.float()
    bg = torch.sigmoid(wf)
    rg = torch.sqrt(1.0 + bg) * torch.exp(-0.5 * F.softplus(wf))
    return bg * branch + rg * resid

def dequant_mxfp4(p_u8, s_u8):
    # p_u8: [N, K/2], s_u8: [N, K/32]
    lo = E2M1[(p_u8 & 0x0F).long()]
    hi = E2M1[(p_u8 >> 4).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(p_u8.shape[0], -1)
    sc = torch.ldexp(torch.ones(1, dtype=torch.float32), s_u8.to(torch.int32) - 127)
    return w * sc.repeat_interleave(32, dim=-1)

with safe_open(f"{MODEL}/model-00001-of-00065.safetensors", framework="pt") as f1:
    emb = f1.get_tensor("tok_embeddings.weight")
    h = emb[torch.tensor(ids, dtype=torch.long)].clone()  # [S, H] fp32

S = len(ids)
pos = torch.arange(S)

for li in range(4):
    shard = f"{MODEL}/model-{li+2:05d}-of-00065.safetensors"
    with safe_open(shard, framework="pt") as f:
        def T(k): return f.get_tensor(f"layers.{li}.{k}")
        resid = h
        x = rms_norm(h, T("attention_norm.weight")).to(torch.bfloat16)
        qkv = F.linear(x, T("attention.wqkv.weight")).view(S, NH + 2 * NKV, HD)
        q, k, v = qkv.split((NH, NKV, NKV), dim=1)
        q = rms_norm(q, T("attention.q_norm.weight"))
        k = rms_norm(k, T("attention.k_norm.weight"))
        is_global = ((li + 1) % 4 == 0)
        if not is_global:
            q, k = apply_rope(q, k, pos)
        # GQA
        kr = k.repeat_interleave(NH // NKV, dim=1)
        vr = v.repeat_interleave(NH // NKV, dim=1)
        # [NH, S, HD]
        qt, kt, vt = q.transpose(0, 1).float(), kr.transpose(0, 1).float(), vr.transpose(0, 1).float()
        scores = torch.matmul(qt, kt.transpose(-2, -1)) * (HD ** -0.5)
        mask = torch.triu(torch.full((S, S), float("-inf")), diagonal=1)
        probs = F.softmax(scores + mask, dim=-1).to(torch.bfloat16).float()
        ao = torch.matmul(probs, vt).to(torch.bfloat16).transpose(0, 1).reshape(S, H)
        ao = F.linear(ao, T("attention.wo.weight")).float()
        ao = rms_norm(ao, T("post_attention_norm.weight"))
        h = res_gate(ao, resid, T("post_attention_residual.scale"))

        resid = h
        x = rms_norm(h, T("ffn_norm.weight")).to(torch.bfloat16)
        if li == 0:
            up = F.relu(F.linear(x, T("feed_forward.up.weight"))).square()
            ffn = F.linear(up, T("feed_forward.down.weight")).float()
        else:
            gk = T("feed_forward.gate_kernel")  # [8192, 256]
            rlog = F.linear(x.float(), gk.T.float())
            sc = torch.sigmoid(rlog)
            bias = T("feed_forward.router_bias").float()
            tids = (sc + bias).topk(8, dim=-1).indices
            tw = sc.gather(1, tids)
            tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20) * RSCALE).to(torch.bfloat16).float()
            up_p, up_s = T("feed_forward.up_proj"), T("feed_forward.up_proj_scale")
            dn_p, dn_s = T("feed_forward.down_proj"), T("feed_forward.down_proj_scale")
            enorm = T("feed_forward.expert_output_norm.scale")
            ffn = torch.zeros(S, H, dtype=torch.float32)
            for r in range(S):
                for slot in range(8):
                    e = int(tids[r, slot].item())
                    wu = dequant_mxfp4(up_p[e], up_s[e])
                    wd = dequant_mxfp4(dn_p[e], dn_s[e])
                    act = F.relu(F.linear(x[r:r+1].float(), wu).to(torch.bfloat16)).square()
                    out = F.linear(act.float(), wd).to(torch.bfloat16)
                    out = (F.rms_norm(out.float(), (H,), eps=EPS) * enorm[e].float()).to(torch.bfloat16)
                    ffn[r] += tw[r, slot] * out[0].float()
            # Shared expert — test BOTH [N, K] and [K, N] if li == 1!
            su = T("feed_forward.shared_up_proj")
            sd = T("feed_forward.shared_down_proj")
            sn = T("feed_forward.shared_expert_output_norm.scale")
            sh_act = F.relu(F.linear(x, su)).square()
            sh_out = rms_norm(F.linear(sh_act, sd), sn)
            ffn = ffn + sh_out.float()
            if li == 1:
                print(f"L1 tids[0]={tids[0].tolist()} tw[0]={[round(v,4) for v in tw[0].tolist()]}")
        ffn = rms_norm(ffn, T("post_ffn_norm.weight"))
        h = res_gate(ffn, resid, T("post_ffn_residual.scale"))

    if li in (0, 3):
        tf_bin = "ergo_l1.bin" if li == 0 else "ergo_l4.bin"  # tf-ergo-tp dumps (ERGO_LAYERS=1 / 4, ERGO_DUMP=FILE)
        tf_h = torch.from_numpy(np.fromfile(tf_bin, dtype=np.float32).reshape(S, H))
        diff = (h - tf_h).abs()
        cos = F.cosine_similarity(h.flatten(), tf_h.flatten(), dim=0).item()
        rel = diff.norm().item() / h.norm().item()
        print(f"=== Layer {li+1} PARITY: cos={cos:.7f}, rel_l2={rel:.6f}, max_abs={diff.max().item():.5f}, mean_abs={diff.mean().item():.6f}, ref_std={h.std().item():.4f}, tf_std={tf_h.std().item():.4f} ===")
