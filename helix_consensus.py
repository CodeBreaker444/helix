"""HELIX-Net: Multi-Scale Reliability-Weighted Consensus Watermarking.

================================================================================
ARCHITECTURAL NOVELTY (the decoder)
================================================================================
HiDDeN / MBRS-style extractors read the payload once, from a single feature scale,
with UNIFORM global-average pooling over space. That has two failure modes we
measured empirically:
  * blur       -> attenuates the high-frequency residual; a single fine scale loses it.
  * occlusion  -> cutout / rotation borders corrupt SOME cells, but uniform pooling
                  averages the corrupted cells in with equal weight.

HELIX-Net decodes the payload at EVERY spatial cell of MULTIPLE feature scales
(fine 32x32, mid 16x16, coarse 8x8) and aggregates them by a LEARNED per-cell
RELIABILITY weight -- a soft, content-adaptive spatial+scale consensus:

        m_hat = sum_{s,i} w_{s,i} * logit_{s,i}  /  sum_{s,i} w_{s,i}

The coarse scale survives blur (low-frequency features); the reliability weights
discount cells destroyed by occlusion/borders. Detection is HEAD-FREE: the
inter-cell vote AGREEMENT is ~1 for watermarked images (all cells decode the same
bits) and ~0 for clean images (cells vote at random), so a single statistic gives
calibrated presence detection without a separate (and, in our ablations, unstable)
validity head.

Why this is a real contribution and not the earlier dead-ends:
  * It STRICTLY GENERALIZES the baseline. With `use_reliability=False,
    use_multiscale=False` the decoder is exactly global-average pooling + a linear
    head (for a linear per-cell head, pool(head(f)) == head(pool(f))). So the
    ablation isolates each mechanism against a mathematically exact baseline.
  * The encoder stays CONTENT-INDEPENDENT. Our ablation showed content-conditioning
    (FiLM) destabilises training; all novelty here is in the DECODING path.
  * Zero-initialised reliability heads => training STARTS at uniform pooling and
    learns reliability as a refinement, so it can never start worse than baseline.

Reuses the proven, augmentation-tested pieces (incl. the real differentiable-JPEG
augmentation) from helix_learned_train.py.
"""
import os, time, math, random
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helix_learned_train import (Augment, make_loader, rand_msg, psnr, set_seed, ConvBNReLU)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================== config
@dataclass
class CCfg:
    msg_bits: int = 32
    img_size: int = 128
    enc_hidden: int = 64
    dec_hidden: int = 64
    res_scale: float = 8.0
    rel_tau: float = 1.0             # reliability temperature (softplus(rel/tau))
    crop_scale: tuple = (0.15, 1.0)
    crop_ratio: tuple = (0.75, 1.333)
    batch: int = 16
    epochs: int = 300
    lr: float = 2e-4
    img_loss_w: float = 1.5
    msg_loss_w: float = 1.0
    eval_every: int = 10
    target_bitacc: float = 0.97
    target_psnr: float = 33.0
    # --- ablation switches (both True = full HELIX-Net) ---
    use_reliability: bool = True    # False -> uniform weights (average pooling)
    use_multiscale: bool = True     # False -> coarse scale only (single-scale)
    data_dir: str = ""
    val_dir: str = ""
    out_dir: str = "runs/helix_consensus"
    resume: str = ""
    amp: bool = True
    num_workers: int = 2
    seed: int = 0


# ============================================================== encoder (content-INDEPENDENT, proven)
class Encoder(nn.Module):
    """HiDDeN-style tile+concat encoder -- identical design to the winning lean baseline.
    Content-independent on purpose (content-conditioning was shown to break training)."""
    def __init__(self, cfg: CCfg):
        super().__init__()
        h, L = cfg.enc_hidden, cfg.msg_bits
        self.pre = ConvBNReLU(3, h)
        self.body = nn.Sequential(ConvBNReLU(h, h), ConvBNReLU(h, h), ConvBNReLU(h, h))
        self.after = nn.Sequential(ConvBNReLU(h + L + 3, h), ConvBNReLU(h, h))
        self.out = nn.Conv2d(h, 3, 1)
        self.res_scale = cfg.res_scale
        self.L = L

    def forward(self, x, m):
        feat = self.body(self.pre(x))
        B, _, H, W = x.shape
        msg_map = m.view(B, self.L, 1, 1).expand(B, self.L, H, W)
        feat = self.after(torch.cat([feat, msg_map, x], dim=1))
        res = torch.tanh(self.out(feat)) * (self.res_scale / 255.0)
        return torch.clamp(x + res, 0.0, 1.0)


# ============================================================== decoder (THE NOVELTY)
class ConsensusExtractor(nn.Module):
    """Per-cell, multi-scale decode + learned reliability-weighted consensus aggregation."""
    def __init__(self, cfg: CCfg):
        super().__init__()
        h, L = cfg.dec_hidden, cfg.msg_bits
        self.stem = ConvBNReLU(3, h)                                     # 128
        self.to32 = nn.Sequential(ConvBNReLU(h, h, s=2), ConvBNReLU(h, h, s=2))   # 128->64->32 (fine)
        self.to16 = ConvBNReLU(h, 2 * h, s=2)                            # 32->16 (mid)
        self.to8  = ConvBNReLU(2 * h, 2 * h, s=2)                        # 16->8  (coarse, blur-robust)
        # per-scale per-cell payload + reliability heads (1x1 conv == per-cell linear)
        self.log32, self.rel32 = nn.Conv2d(h, L, 1),     nn.Conv2d(h, 1, 1)
        self.log16, self.rel16 = nn.Conv2d(2 * h, L, 1), nn.Conv2d(2 * h, 1, 1)
        self.log8,  self.rel8  = nn.Conv2d(2 * h, L, 1), nn.Conv2d(2 * h, 1, 1)
        for rel in (self.rel32, self.rel16, self.rel8):                  # zero-init -> starts at UNIFORM pooling
            nn.init.zeros_(rel.weight); nn.init.zeros_(rel.bias)
        self.tau = cfg.rel_tau
        self.use_rel = cfg.use_reliability
        self.use_ms = cfg.use_multiscale

    def _scales(self, x):
        s = self.stem(x)
        f32 = self.to32(s); f16 = self.to16(f32); f8 = self.to8(f16)
        alls = [(self.log32(f32), self.rel32(f32)),
                (self.log16(f16), self.rel16(f16)),
                (self.log8(f8),  self.rel8(f8))]
        return alls if self.use_ms else [alls[-1]]                       # coarse-only if single-scale

    def _w(self, rel):
        if not self.use_rel:
            return torch.ones_like(rel)
        return F.softplus(rel / self.tau) + 1e-4                         # >=0, ~uniform at init (zero-init)

    def forward(self, x, return_maps=False):
        scales = self._scales(x)
        num = den = 0.0
        for lm, rel in scales:
            w = self._w(rel)
            num = num + (lm * w).flatten(2).sum(-1)                      # (B,L)
            den = den + w.flatten(2).sum(-1)                             # (B,1)
        agg = num / (den + 1e-6)                                         # reliability-weighted consensus logits
        if return_maps:
            return agg, scales
        return agg

    def consensus(self, x):
        """Head-free detection score in [0,1]: reliability-weighted inter-cell vote agreement.
        Watermarked -> cells agree -> ~1 ; clean -> cells vote ~50/50 -> ~0."""
        scales = self._scales(x)
        vnum = vden = 0.0
        for lm, rel in scales:
            w = self._w(rel)
            vnum = vnum + ((lm > 0).float() * w).flatten(2).sum(-1)      # (B,L) weighted #votes for '1'
            vden = vden + w.flatten(2).sum(-1)                           # (B,1)
        frac = vnum / (vden + 1e-6)                                      # (B,L) weighted P(bit=1)
        return (2.0 * (frac - 0.5).abs()).mean(1)                        # (B,)

    @torch.no_grad()
    def reliability_map(self, x):
        """(B,1,H,W) heatmap of where the decoder trusts the signal -- for paper figures."""
        H, W = x.shape[2:]
        scales = self._scales(x)
        acc = 0.0
        for lm, rel in scales:
            w = self._w(rel)
            acc = acc + F.interpolate(w, size=(H, W), mode="nearest")
        return acc / len(scales)


# ============================================================== detection-metric helpers
def _auroc(pos, neg):
    p, n = pos.reshape(-1, 1), neg.reshape(1, -1)
    return ((p > n).float().mean() + 0.5 * (p == n).float().mean()).item()

def _tpr_at_fpr(pos, neg, target_fpr=0.01):
    thr = torch.quantile(neg, 1.0 - target_fpr)
    return (pos > thr).float().mean().item(), float(thr)


# ============================================================== eval
@torch.no_grad()
def evaluate(enc, ext, aug, cfg, val_batches, draws=5):
    enc.eval(); ext.eval()
    x0 = val_batches[0].to(DEVICE); m0 = rand_msg(x0.size(0), cfg.msg_bits, DEVICE)
    wm0 = enc(x0, m0); fid = psnr(wm0, x0)
    t = time.time(); _ = ext(wm0)
    if DEVICE == "cuda": torch.cuda.synchronize()
    ms = (time.time() - t) * 1000 / x0.size(0)

    acc = {op: [] for op in Augment.OPS}
    for xb in val_batches:
        x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); wm = enc(x, m)
        for op in Augment.OPS:
            n = 1 if op == "identity" else draws
            for _ in range(n):
                pred = (torch.sigmoid(ext(aug.apply(wm, op))) > 0.5).float()
                acc[op].append((pred == m).float().mean().item())
    rows = {op: float(np.mean(v)) for op, v in acc.items()}
    worst = min(rows.values())

    # ---- detection: (a) payload bit-match, (b) head-free consensus agreement ----
    BM_P, BM_N, CO_P, CO_N = [], [], [], []
    for xb in val_batches:
        x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); wm = enc(x, m)
        BM_P.append(((torch.sigmoid(ext(wm)) > 0.5).float() == m).float().sum(1))
        BM_N.append(((torch.sigmoid(ext(x)) > 0.5).float() == m).float().sum(1))
        CO_P.append(ext.consensus(wm)); CO_N.append(ext.consensus(x))
    bmp, bmn = torch.cat(BM_P), torch.cat(BM_N)
    cop, con = torch.cat(CO_P), torch.cat(CO_N)
    bm = {"auroc": _auroc(bmp, bmn), "tpr@1%fpr": _tpr_at_fpr(bmp, bmn)[0],
          "pos_bits": bmp.mean().item(), "neg_bits": bmn.mean().item(), "n_bits": cfg.msg_bits}
    cons = {"auroc": _auroc(cop, con), "tpr@1%fpr": _tpr_at_fpr(cop, con)[0],
            "pos": cop.mean().item(), "neg": con.mean().item()}

    good = (worst >= cfg.target_bitacc) and (fid >= cfg.target_psnr) and (bm["auroc"] >= 0.99)
    enc.train(); ext.train()
    return {"psnr": fid, "ms_per_img": ms, "bitacc": rows, "worst": worst, "good": good,
            "bitmatch": bm, "consensus": cons}


def _print_eval(epoch, r):
    print(f"\n[eval @ {epoch}]  PSNR={r['psnr']:.1f}  detect={r['ms_per_img']:.2f} ms/img  "
          f"worst-bitacc={r['worst']:.3f}   {'>>> GOOD' if r['good'] else 'not yet'}")
    print("   bitacc: " + "  ".join(f"{k}:{v:.3f}" for k, v in r["bitacc"].items()))
    b, c = r["bitmatch"], r["consensus"]
    print(f"   detection: bit-match AUROC={b['auroc']:.3f} TPR@1%FPR={b['tpr@1%fpr']:.3f} "
          f"(wm {b['pos_bits']:.1f} vs clean {b['neg_bits']:.1f}/{b['n_bits']}) | "
          f"consensus AUROC={c['auroc']:.3f} (wm {c['pos']:.2f} vs clean {c['neg']:.2f})")


# ============================================================== train
def build(cfg):
    set_seed(cfg.seed)
    enc, ext = Encoder(cfg).to(DEVICE), ConsensusExtractor(cfg).to(DEVICE)
    pe = sum(p.numel() for p in enc.parameters()); px = sum(p.numel() for p in ext.parameters())
    print(f"[HELIX-Net] encoder {pe/1e6:.2f}M | extractor {px/1e6:.2f}M | "
          f"reliability={cfg.use_reliability} multiscale={cfg.use_multiscale}")
    return enc, ext


def train_consensus(cfg=CCfg()):
    os.makedirs(cfg.out_dir, exist_ok=True)
    enc, ext = build(cfg)
    if getattr(cfg, "resume", "") and os.path.exists(cfg.resume):
        ck = torch.load(cfg.resume, map_location=DEVICE)
        enc.load_state_dict(ck["enc"]); ext.load_state_dict(ck["ext"])
        print(f"[resume] warm-started from {cfg.resume}")
    aug = Augment(cfg.crop_scale, cfg.crop_ratio).to(DEVICE)
    opt = torch.optim.Adam(list(enc.parameters()) + list(ext.parameters()), lr=cfg.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and DEVICE == "cuda"))
    loader = make_loader(cfg, train=True)
    vl = make_loader(cfg, train=False)
    val_batches = [b[0] for i, b in enumerate(vl) if i < 8]

    best = -1.0
    for epoch in range(cfg.epochs):
        enc.train(); ext.train(); t0 = time.time(); ml = il = 0.0; nb = 0
        for batch in loader:
            x = batch[0].to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.amp and DEVICE == "cuda")):
                wm = enc(x, m)
                att = aug.random_apply(wm)
                logits = ext(att)
                loss_msg = F.binary_cross_entropy_with_logits(logits, m)
                loss_img = F.mse_loss(wm, x)
                loss = cfg.msg_loss_w * loss_msg + cfg.img_loss_w * loss_img
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ml += loss_msg.item(); il += loss_img.item(); nb += 1
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            r = evaluate(enc, ext, aug, cfg, val_batches)
            print(f"epoch {epoch:3d}  msg={ml/nb:.4f} img={il/nb:.4f} ({time.time()-t0:.1f}s)", end="")
            _print_eval(epoch, r)
            ck = {"enc": enc.state_dict(), "ext": ext.state_dict(), "cfg": cfg.__dict__, "eval": r}
            torch.save(ck, os.path.join(cfg.out_dir, "last.pt"))
            score = r["worst"] + 0.01 * r["psnr"] + 0.1 * r["bitmatch"]["auroc"]
            if score > best:
                best = score; torch.save(ck, os.path.join(cfg.out_dir, "best.pt"))
                print(f"   * best (worst-bitacc {r['worst']:.3f}, det-AUROC {r['bitmatch']['auroc']:.3f})")
            if r["good"]:
                print("   targets reached; you can stop.")
    print("done. best:", os.path.join(cfg.out_dir, "best.pt"))
    return enc, ext


# ============================================================== fast detection (deployment)
@torch.no_grad()
def detect(ext, image_chw_01, msg_bits):
    ext.eval()
    x = image_chw_01.unsqueeze(0).to(DEVICE) if image_chw_01.dim() == 3 else image_chw_01.to(DEVICE)
    logits = ext(x)
    bits = (torch.sigmoid(logits) > 0.5).int().flatten()[:msg_bits]
    present = ext.consensus(x).item()                       # [0,1] head-free presence score
    return bits, present


def smoke_test_net():
    """CPU/GPU shape+learn check over all four ablation configs."""
    for ur in (False, True):
        for um in (False, True):
            cfg = CCfg(msg_bits=16, img_size=64, epochs=1, use_reliability=ur, use_multiscale=um,
                       out_dir="runs/_smoke_consensus")
            enc, ext = build(cfg)
            aug = Augment(cfg.crop_scale, cfg.crop_ratio).to(DEVICE)
            x = torch.rand(4, 3, 64, 64, device=DEVICE); m = rand_msg(4, cfg.msg_bits, DEVICE)
            wm = enc(x, m); logits = ext(aug.random_apply(wm))
            assert logits.shape == (4, cfg.msg_bits), logits.shape
            assert ext.consensus(wm).shape == (4,)
            assert ext.reliability_map(x).shape == (4, 1, 64, 64)
            r = evaluate(enc, ext, aug, cfg, [x.cpu(), x.cpu()], draws=2)
            print(f"  ok rel={ur} ms={um}: worst={r['worst']:.3f} "
                  f"det-AUROC={r['bitmatch']['auroc']:.3f} cons-AUROC={r['consensus']['auroc']:.3f}")
    print("smoke test passed.")


if __name__ == "__main__":
    smoke_test_net()
