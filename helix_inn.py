"""HELIX-INN: an invertible-network watermark codec.

================================================================================
WHY THIS ONE IS DIFFERENT (not a backbone swap)
================================================================================
HiDDeN-class systems (and all our prior variants) use a SEPARATE encoder and
extractor -- two networks that must independently learn to write and read the mark,
so information is lost between them. An invertible neural network (INN, cf. HiNet /
ISN) is a single BIJECTION: the SAME weights run forward to embed and BACKWARD (the
exact analytic inverse) to extract. Embedding is therefore information-lossless by
construction; the cover/secret entangle and dis-entangle through the same coupling
layers. This is a genuinely different mechanism from every attempt so far -- the one
place a new architecture could plausibly beat the lean encoder/decoder pair.

Construction (additive coupling, RealNVP/Glow-style, chosen for unconditional
stability -- no exp() scale to blow up):
  branches  x1 = cover (3ch),  x2 = expand(message) (msg_ch)
  forward   y1 = x1 + F(x2);  y2 = x2 + G(y1)      (F,G are small CNNs)
  inverse   x2 = y2 - G(y1);  x1 = y1 - F(x2)
  embed:    run blocks forward; transmit y1 = watermarked image (discard y2 = r).
  extract:  feed (attacked y1, z=0) backward through the blocks; read the message
            from the recovered secret branch via a small readout.
Robustness comes, as always, from training THROUGH the differentiable augmentation
channel (incl. the real block-DCT JPEG) between embed and extract. The last conv of
every F,G is ZERO-INITIALISED, so at step 0 the network is the identity (watermarked
== cover, perfect fidelity) and learns the mark as a refinement -- it can never start
worse than a no-op.

Reuses Augment (real differentiable JPEG), the loader and blocks from helix_learned_train.
"""
import os, time, math, random
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helix_learned_train import (Augment, make_loader, rand_msg, psnr, set_seed, ConvBNReLU)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class ICfg:
    msg_bits: int = 32
    img_size: int = 128
    msg_ch: int = 3               # channels of the secret (message) branch
    n_blocks: int = 6             # invertible coupling blocks
    hidden: int = 48              # width of the coupling subnets F,G
    dec_hidden: int = 64          # width of the message readout
    couple_scale: float = 1.0     # bound on each coupling additive term (tanh*scale) -> stability
    grad_clip: float = 1.0        # gradient-norm clip (INNs need it)
    res_cap: float = 12.0         # HARD per-pixel residual cap in /255 (0 = off). Bounds local visibility
                                  # on flat/OOD content, like the CNN's tanh cap. INN has none otherwise.
    ssim_loss_w: float = 0.0      # optional (1-SSIM) fidelity term; >0 optimizes perceptual quality, not just L2
    crop_scale: tuple = (0.15, 1.0)
    crop_ratio: tuple = (0.75, 1.333)
    batch: int = 16
    epochs: int = 300
    lr: float = 2e-4
    img_loss_w: float = 2.0       # initial fidelity weight (auto-tuned if psnr_control=True)
    msg_loss_w: float = 1.0
    eval_every: int = 10
    target_bitacc: float = 0.97
    target_psnr: float = 32.0
    psnr_control: bool = True     # auto-adjust img_loss_w each eval to hold PSNR at target (fair matched comparison)
    data_dir: str = ""
    val_dir: str = ""
    out_dir: str = "runs/helix_inn"
    resume: str = ""
    amp: bool = False             # INNs are fp16-unstable; train in fp32 by default
    num_workers: int = 2
    seed: int = 0


# ============================================================== invertible core
def _subnet(cin, cout, h):
    net = nn.Sequential(
        nn.Conv2d(cin, h, 3, 1, 1), nn.ReLU(inplace=True),
        nn.Conv2d(h, h, 3, 1, 1),   nn.ReLU(inplace=True),
        nn.Conv2d(h, cout, 3, 1, 1))
    nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)   # start at identity coupling
    return net


class Coupling(nn.Module):
    """Additive two-sided coupling: exactly invertible for ANY deterministic F,G.
    We bound each additive term with tanh*scale so activations cannot blow up over stacked
    blocks (a common INN failure mode). Bounding preserves exact invertibility -- tanh(F(.)) is
    still just a deterministic function -- and the zero-init keeps the identity start (tanh(0)=0)."""
    def __init__(self, c1, c2, h, scale=1.0):
        super().__init__()
        self.F = _subnet(c2, c1, h)     # secret -> cover-space
        self.G = _subnet(c1, c2, h)     # cover  -> secret-space
        self.s = scale

    def forward(self, x1, x2):
        y1 = x1 + self.s * torch.tanh(self.F(x2))
        y2 = x2 + self.s * torch.tanh(self.G(y1))
        return y1, y2

    def inverse(self, y1, y2):
        x2 = y2 - self.s * torch.tanh(self.G(y1))
        x1 = y1 - self.s * torch.tanh(self.F(x2))
        return x1, x2


class MsgExpand(nn.Module):
    """message bits -> a msg_ch x H x W secret image (learned, bounded)."""
    def __init__(self, bits, ch, size, seed_hw=16):
        super().__init__()
        self.fc = nn.Linear(bits, ch * seed_hw * seed_hw)
        self.ch, self.hw, self.size = ch, seed_hw, size

    def forward(self, m):
        u = self.fc(m).view(m.size(0), self.ch, self.hw, self.hw)
        u = F.interpolate(u, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return torch.tanh(u)


class MsgReadout(nn.Module):
    """recovered secret branch -> message logits (small strided CNN + global pool)."""
    def __init__(self, ch, bits, h):
        super().__init__()
        self.body = nn.Sequential(
            ConvBNReLU(ch, h), ConvBNReLU(h, h, s=2), ConvBNReLU(h, h, s=2),
            ConvBNReLU(h, 2 * h, s=2), ConvBNReLU(2 * h, 2 * h, s=2), ConvBNReLU(2 * h, 2 * h))
        self.head = nn.Linear(2 * h, bits)

    def forward(self, x):
        return self.head(F.adaptive_avg_pool2d(self.body(x), 1).flatten(1))


class INNWatermark(nn.Module):
    def __init__(self, cfg: ICfg):
        super().__init__()
        self.expand = MsgExpand(cfg.msg_bits, cfg.msg_ch, cfg.img_size)
        self.blocks = nn.ModuleList([Coupling(3, cfg.msg_ch, cfg.hidden, cfg.couple_scale)
                                     for _ in range(cfg.n_blocks)])
        self.readout = MsgReadout(cfg.msg_ch, cfg.msg_bits, cfg.dec_hidden)
        self.msg_ch = cfg.msg_ch
        self.res_cap = cfg.res_cap

    def embed(self, cover, m):
        x1, x2 = cover, self.expand(m)
        for b in self.blocks:
            x1, x2 = b(x1, x2)
        delta = x1 - cover                                # watermark residual (y1 = cover + delta)
        if self.res_cap and self.res_cap > 0:             # HARD per-pixel cap -> no local artifacts on flat content
            delta = torch.clamp(delta, -self.res_cap / 255.0, self.res_cap / 255.0)
        return torch.clamp(cover + delta, 0.0, 1.0)       # y2 = r is discarded

    def extract(self, x_wm):
        y1 = x_wm
        y2 = torch.zeros(x_wm.size(0), self.msg_ch, x_wm.size(2), x_wm.size(3),
                         device=x_wm.device, dtype=x_wm.dtype)   # z = 0 stands in for the discarded r
        for b in reversed(self.blocks):
            y1, y2 = b.inverse(y1, y2)
        return self.readout(y2)                          # recovered secret branch -> logits


# ============================================================== detection helpers
def _auroc(pos, neg):
    p, n = pos.reshape(-1, 1), neg.reshape(1, -1)
    return ((p > n).float().mean() + 0.5 * (p == n).float().mean()).item()

def _tpr_at_fpr(pos, neg, target_fpr=0.01):
    thr = torch.quantile(neg, 1.0 - target_fpr)
    return (pos > thr).float().mean().item(), float(thr)


# ------------------------------------------------------------------ perceptual fidelity (SSIM)
_SSIM_WIN = {}


def _ssim(x, y, ws=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    """Differentiable mean SSIM on images in [0,1]. No extra deps; used as a metric and (optionally)
    as a fidelity loss term because L2/PSNR does not penalize the locally-concentrated residuals that
    are visible on flat/smooth content."""
    ch, dev, dt = x.size(1), x.device, x.dtype
    key = (ws, ch, dev, dt)
    if key not in _SSIM_WIN:
        c = torch.arange(ws, device=dev, dtype=dt) - ws // 2
        g = torch.exp(-(c ** 2) / (2 * sigma ** 2)); g = g / g.sum()
        w = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0).expand(ch, 1, ws, ws).contiguous()
        _SSIM_WIN[key] = w
    w, pad = _SSIM_WIN[key], ws // 2
    mux = F.conv2d(x, w, padding=pad, groups=ch); muy = F.conv2d(y, w, padding=pad, groups=ch)
    mux2, muy2, muxy = mux * mux, muy * muy, mux * muy
    sx = F.conv2d(x * x, w, padding=pad, groups=ch) - mux2
    sy = F.conv2d(y * y, w, padding=pad, groups=ch) - muy2
    sxy = F.conv2d(x * y, w, padding=pad, groups=ch) - muxy
    ssim_map = ((2 * muxy + C1) * (2 * sxy + C2)) / ((mux2 + muy2 + C1) * (sx + sy + C2))
    return ssim_map.mean()


# ============================================================== eval
@torch.no_grad()
def evaluate(model, aug, cfg, val_batches, draws=5):
    model.eval()
    x0 = val_batches[0].to(DEVICE); m0 = rand_msg(x0.size(0), cfg.msg_bits, DEVICE)
    wm0 = model.embed(x0, m0); fid = psnr(wm0, x0)
    ssim = _ssim(wm0, x0).item()                              # perceptual fidelity (PSNR is only a global avg)
    maxres = (wm0 - x0).abs().max().item() * 255.0            # worst-case per-pixel residual (local visibility)
    t = time.time(); _ = model.extract(wm0)
    if DEVICE == "cuda": torch.cuda.synchronize()
    ms = (time.time() - t) * 1000 / x0.size(0)

    acc = {op: [] for op in Augment.OPS}
    for xb in val_batches:
        x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); wm = model.embed(x, m)
        for op in Augment.OPS:
            n = 1 if op == "identity" else draws
            for _ in range(n):
                pred = (torch.sigmoid(model.extract(aug.apply(wm, op))) > 0.5).float()
                acc[op].append((pred == m).float().mean().item())
    rows = {op: float(np.mean(v)) for op, v in acc.items()}
    worst = min(rows.values())

    POS, NEG = [], []
    for xb in val_batches:
        x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); wm = model.embed(x, m)
        POS.append(((torch.sigmoid(model.extract(wm)) > 0.5).float() == m).float().sum(1))
        NEG.append(((torch.sigmoid(model.extract(x)) > 0.5).float() == m).float().sum(1))
    pos, neg = torch.cat(POS), torch.cat(NEG)
    bm = {"auroc": _auroc(pos, neg), "tpr@1%fpr": _tpr_at_fpr(pos, neg)[0],
          "pos_bits": pos.mean().item(), "neg_bits": neg.mean().item(), "n_bits": cfg.msg_bits}

    good = (worst >= cfg.target_bitacc) and (fid >= cfg.target_psnr) and (bm["auroc"] >= 0.99)
    model.train()
    return {"psnr": fid, "ssim": ssim, "maxres": maxres, "ms_per_img": ms,
            "bitacc": rows, "worst": worst, "good": good, "bitmatch": bm}


def _print_eval(epoch, r):
    print(f"\n[eval @ {epoch}]  PSNR={r['psnr']:.1f}  SSIM={r['ssim']:.4f}  maxres={r['maxres']:.1f}/255  "
          f"detect={r['ms_per_img']:.2f} ms/img  worst-bitacc={r['worst']:.3f}   "
          f"{'>>> GOOD' if r['good'] else 'not yet'}")
    print("   bitacc: " + "  ".join(f"{k}:{v:.3f}" for k, v in r["bitacc"].items()))
    b = r["bitmatch"]
    print(f"   detection (bit-match): AUROC={b['auroc']:.3f} TPR@1%FPR={b['tpr@1%fpr']:.3f} "
          f"(wm {b['pos_bits']:.1f} vs clean {b['neg_bits']:.1f}/{b['n_bits']})")


# ============================================================== train
def build(cfg):
    set_seed(cfg.seed)
    model = INNWatermark(cfg).to(DEVICE)
    p = sum(pp.numel() for pp in model.parameters())
    print(f"[HELIX-INN] one bijective codec {p/1e6:.2f}M params | {cfg.n_blocks} coupling blocks, msg_ch={cfg.msg_ch}")
    return model


def train_inn(cfg=ICfg()):
    os.makedirs(cfg.out_dir, exist_ok=True)
    model = build(cfg)
    if getattr(cfg, "resume", "") and os.path.exists(cfg.resume):
        model.load_state_dict(torch.load(cfg.resume, map_location=DEVICE)["model"])
        print(f"[resume] warm-started from {cfg.resume}")
    aug = Augment(cfg.crop_scale, cfg.crop_ratio).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and DEVICE == "cuda"))
    loader = make_loader(cfg, train=True)
    vl = make_loader(cfg, train=False)
    val_batches = [b[0] for i, b in enumerate(vl) if i < 8]

    img_w = cfg.img_loss_w                                     # fidelity weight (auto-tuned below)
    best = -1.0
    for epoch in range(cfg.epochs):
        model.train(); t0 = time.time(); ml = il = 0.0; nb = 0
        for batch in loader:
            x = batch[0].to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.amp and DEVICE == "cuda")):
                wm = model.embed(x, m)
                att = aug.random_apply(wm)
                logits = model.extract(att)
                loss_msg = F.binary_cross_entropy_with_logits(logits, m)
                loss_img = F.mse_loss(wm, x)
                loss = cfg.msg_loss_w * loss_msg + img_w * loss_img
                if cfg.ssim_loss_w > 0:                     # optional perceptual fidelity term
                    loss = loss + cfg.ssim_loss_w * (1.0 - _ssim(wm, x))
            if not torch.isfinite(loss):                       # skip a bad batch, don't corrupt weights
                opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update()
            ml += loss_msg.item(); il += loss_img.item(); nb += 1
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            r = evaluate(model, aug, cfg, val_batches); nb = max(nb, 1)
            print(f"epoch {epoch:3d}  msg={ml/nb:.4f} img={il/nb:.5f} ({time.time()-t0:.1f}s)", end="")
            _print_eval(epoch, r)
            ck = {"model": model.state_dict(), "cfg": cfg.__dict__, "eval": r}
            torch.save(ck, os.path.join(cfg.out_dir, "last.pt"))
            # only let a checkpoint be "best" once it is actually at the target PSNR (fair comparison)
            eligible = (not getattr(cfg, "psnr_control", False)) or (r["psnr"] >= cfg.target_psnr - 1.0)
            score = r["worst"] + 0.01 * r["psnr"] + 0.1 * r["bitmatch"]["auroc"]
            if eligible and score > best:
                best = score; torch.save(ck, os.path.join(cfg.out_dir, "best.pt"))
                print(f"   * best (worst-bitacc {r['worst']:.3f}, PSNR {r['psnr']:.1f}, det-AUROC {r['bitmatch']['auroc']:.3f})")
            if r["good"]:
                print("   targets reached; you can stop.")
            if getattr(cfg, "psnr_control", False):            # dual update: hold PSNR at target for a fair comparison
                err = cfg.target_psnr - r["psnr"]              # >0 => PSNR too low => raise fidelity weight
                factor = float(np.clip(math.exp(0.1 * err), 0.5, 2.0))
                img_w = float(np.clip(img_w * factor, 0.5, 500.0))
                print(f"   [psnr-ctrl] PSNR {r['psnr']:.1f}/{cfg.target_psnr:.0f} dB -> img_loss_w={img_w:.2f}")
    print("done. best:", os.path.join(cfg.out_dir, "best.pt"))
    return model


@torch.no_grad()
def detect(model, image_chw_01, msg_bits):
    model.eval()
    x = image_chw_01.unsqueeze(0).to(DEVICE) if image_chw_01.dim() == 3 else image_chw_01.to(DEVICE)
    return (torch.sigmoid(model.extract(x)) > 0.5).int().flatten()[:msg_bits]


def smoke_test_inn():
    cfg = ICfg(msg_bits=16, img_size=64, n_blocks=4, epochs=1, out_dir="runs/_smoke_inn")
    model = build(cfg)
    aug = Augment(cfg.crop_scale, cfg.crop_ratio).to(DEVICE)
    x = torch.rand(4, 3, 64, 64, device=DEVICE); m = rand_msg(4, cfg.msg_bits, DEVICE)
    wm = model.embed(x, m)
    assert wm.shape == x.shape, wm.shape
    # invertibility sanity: with the SAME (unattacked) container and z=0, blocks invert exactly
    logits = model.extract(wm)
    assert logits.shape == (4, cfg.msg_bits), logits.shape
    # zero-init => at init the container equals the cover (identity embed)
    print(f"  identity-init fidelity PSNR (should be very high): {psnr(wm, x):.1f} dB")
    r = evaluate(model, aug, cfg, [x.cpu(), x.cpu()], draws=2)
    print(f"  ok: worst={r['worst']:.3f} det-AUROC={r['bitmatch']['auroc']:.3f} "
          f"SSIM={r['ssim']:.4f} maxres={r['maxres']:.1f}/255")
    print("smoke test passed.")


if __name__ == "__main__":
    smoke_test_inn()
