"""HELIX-Sync: a self-synchronizing, perceptually-masked learned watermark.

================================================================================
WHY THIS ARCHITECTURE (reasoned from the failures of the freq/content/consensus attempts)
================================================================================
Three prior additions failed, and the failures are diagnostic:
  * content-conditioning changed the message->residual MAP per image -> extractor
    cannot learn a fixed decode (so the message encoding MUST stay content-independent);
  * a frequency branch injected a competing second copy of the message -> interference;
  * multiscale / reliability were DECODER-side, and a decoder cannot recover signal the
    encoder already lost to an attack (blur kills the encoder's high-freq energy before
    the decoder sees it), while reliability weighting only helps LOCALIZED corruption --
    but blur is uniform and crop FILLS the frame, so it had nothing to grip.

That isolates where architecture can still win. Blur/JPEG/noise are energy-vs-
imperceptibility tradeoffs the lean encoder already sits near-optimally on. Crop/rotate/
resize are GEOMETRIC DESYNCHRONIZATION: a global-pool CNN is translation-robust but only
approximately scale/rotation-robust (it must memorize invariance), which is exactly why
crop caps at ~0.92. So we add two content-independent mechanisms the baseline lacks:

  (1) SYNCHRONIZATION -- a Spatial-Transformer registration head that predicts an affine
      theta and warps the image back to a canonical frame BEFORE the lean decoder reads it.
      Identity-initialized, trained through the geometric augmentations, it learns to undo
      crop/scale/rotation. This is a mechanism plain global pooling structurally lacks.

  (2) PERCEPTUAL MASK -- a content-adaptive AMPLITUDE mask on the encoder residual. It
      modulates only the *strength* per pixel (message-independent), concentrating energy
      in textured regions where the JND is high, so more watermark survives at the SAME
      PSNR. Crucially it does NOT change the message->pattern map, so unlike FiLM it does
      not destabilise training.

Both are neutral/identity-initialized, so training STARTS at the exact lean baseline and
can only refine from there -- guaranteeing the ablation is honest and can never start worse.
Toggles `use_sync`, `use_mask` give a clean 2x2 study against the baseline (off/off).

Reuses the proven Augment (real differentiable JPEG), loader and blocks from helix_learned_train.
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
class SCfg:
    msg_bits: int = 32
    img_size: int = 128
    enc_hidden: int = 64
    dec_hidden: int = 64
    stn_hidden: int = 32
    res_scale: float = 8.0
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
    # --- ablation switches (both True = full HELIX-Sync) ---
    use_sync: bool = True     # STN registration front-end on the decoder (geometric robustness)
    use_mask: bool = True     # content-adaptive perceptual amplitude mask on the encoder
    data_dir: str = ""
    val_dir: str = ""
    out_dir: str = "runs/helix_sync"
    resume: str = ""
    amp: bool = True
    num_workers: int = 2
    seed: int = 0


# ============================================================== encoder (content-independent message; optional perceptual mask)
class Encoder(nn.Module):
    def __init__(self, cfg: SCfg):
        super().__init__()
        h, L = cfg.enc_hidden, cfg.msg_bits
        self.pre = ConvBNReLU(3, h)
        self.body = nn.Sequential(ConvBNReLU(h, h), ConvBNReLU(h, h), ConvBNReLU(h, h))
        self.after = nn.Sequential(ConvBNReLU(h + L + 3, h), ConvBNReLU(h, h))
        self.out = nn.Conv2d(h, 3, 1)
        self.res_scale, self.L, self.use_mask = cfg.res_scale, L, cfg.use_mask
        if cfg.use_mask:
            self.mask = nn.Sequential(ConvBNReLU(3, h), nn.Conv2d(h, 1, 1))
            nn.init.zeros_(self.mask[-1].weight); nn.init.zeros_(self.mask[-1].bias)   # -> factor 1 (neutral)

    def forward(self, x, m):
        feat = self.body(self.pre(x))
        B, _, H, W = x.shape
        mm = m.view(B, self.L, 1, 1).expand(B, self.L, H, W)
        feat = self.after(torch.cat([feat, mm, x], dim=1))
        res = torch.tanh(self.out(feat)) * (self.res_scale / 255.0)            # message-dependent pattern
        if self.use_mask:
            res = res * (2.0 * torch.sigmoid(self.mask(x)))                    # message-INDEPENDENT amplitude in [0,2], init 1
        return torch.clamp(x + res, 0.0, 1.0)


# ============================================================== decoder (optional STN registration + lean average-pool extractor)
class SyncExtractor(nn.Module):
    def __init__(self, cfg: SCfg):
        super().__init__()
        h = cfg.dec_hidden
        self.use_sync = cfg.use_sync
        if cfg.use_sync:
            hl = cfg.stn_hidden
            self.loc = nn.Sequential(
                ConvBNReLU(3, hl), ConvBNReLU(hl, hl, s=2), ConvBNReLU(hl, hl, s=2),
                ConvBNReLU(hl, 2 * hl, s=2), ConvBNReLU(2 * hl, 2 * hl, s=2))
            self.theta = nn.Linear(2 * hl, 6)
            nn.init.zeros_(self.theta.weight)                                  # start at IDENTITY warp (= baseline)
            self.theta.bias.data = torch.tensor([1., 0., 0., 0., 1., 0.])
        self.body = nn.Sequential(
            ConvBNReLU(3, h), ConvBNReLU(h, h, s=2), ConvBNReLU(h, h, s=2),
            ConvBNReLU(h, 2 * h, s=2), ConvBNReLU(2 * h, 2 * h, s=2), ConvBNReLU(2 * h, 2 * h))
        self.head = nn.Linear(2 * h, cfg.msg_bits)

    def register(self, x):
        f = F.adaptive_avg_pool2d(self.loc(x), 1).flatten(1)
        theta = self.theta(f).view(-1, 2, 3)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, grid, align_corners=False, padding_mode="border")

    def forward(self, x, return_theta=False):
        xr = self.register(x) if self.use_sync else x
        h = F.adaptive_avg_pool2d(self.body(xr), 1).flatten(1)
        logits = self.head(h)
        if return_theta and self.use_sync:
            f = F.adaptive_avg_pool2d(self.loc(x), 1).flatten(1)
            return logits, self.theta(f).view(-1, 2, 3)
        return logits


# ============================================================== detection metric helpers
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

    POS, NEG = [], []
    for xb in val_batches:
        x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); wm = enc(x, m)
        POS.append(((torch.sigmoid(ext(wm)) > 0.5).float() == m).float().sum(1))
        NEG.append(((torch.sigmoid(ext(x)) > 0.5).float() == m).float().sum(1))
    pos, neg = torch.cat(POS), torch.cat(NEG)
    bm = {"auroc": _auroc(pos, neg), "tpr@1%fpr": _tpr_at_fpr(pos, neg)[0],
          "pos_bits": pos.mean().item(), "neg_bits": neg.mean().item(), "n_bits": cfg.msg_bits}

    good = (worst >= cfg.target_bitacc) and (fid >= cfg.target_psnr) and (bm["auroc"] >= 0.99)
    enc.train(); ext.train()
    return {"psnr": fid, "ms_per_img": ms, "bitacc": rows, "worst": worst, "good": good, "bitmatch": bm}


def _print_eval(epoch, r):
    print(f"\n[eval @ {epoch}]  PSNR={r['psnr']:.1f}  detect={r['ms_per_img']:.2f} ms/img  "
          f"worst-bitacc={r['worst']:.3f}   {'>>> GOOD' if r['good'] else 'not yet'}")
    print("   bitacc: " + "  ".join(f"{k}:{v:.3f}" for k, v in r["bitacc"].items()))
    b = r["bitmatch"]
    print(f"   detection (bit-match): AUROC={b['auroc']:.3f} TPR@1%FPR={b['tpr@1%fpr']:.3f} "
          f"(wm {b['pos_bits']:.1f} vs clean {b['neg_bits']:.1f}/{b['n_bits']})")


# ============================================================== train
def build(cfg):
    set_seed(cfg.seed)
    enc, ext = Encoder(cfg).to(DEVICE), SyncExtractor(cfg).to(DEVICE)
    pe = sum(p.numel() for p in enc.parameters()); px = sum(p.numel() for p in ext.parameters())
    print(f"[HELIX-Sync] encoder {pe/1e6:.2f}M | extractor {px/1e6:.2f}M | sync={cfg.use_sync} mask={cfg.use_mask}")
    return enc, ext


def train_sync(cfg=SCfg()):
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


@torch.no_grad()
def detect(ext, image_chw_01, msg_bits):
    ext.eval()
    x = image_chw_01.unsqueeze(0).to(DEVICE) if image_chw_01.dim() == 3 else image_chw_01.to(DEVICE)
    return (torch.sigmoid(ext(x)) > 0.5).int().flatten()[:msg_bits]


def smoke_test_sync():
    for us in (False, True):
        for um in (False, True):
            cfg = SCfg(msg_bits=16, img_size=64, epochs=1, use_sync=us, use_mask=um, out_dir="runs/_smoke_sync")
            enc, ext = build(cfg)
            aug = Augment(cfg.crop_scale, cfg.crop_ratio).to(DEVICE)
            x = torch.rand(4, 3, 64, 64, device=DEVICE); m = rand_msg(4, cfg.msg_bits, DEVICE)
            wm = enc(x, m); logits = ext(aug.random_apply(wm))
            assert logits.shape == (4, cfg.msg_bits), logits.shape
            r = evaluate(enc, ext, aug, cfg, [x.cpu(), x.cpu()], draws=2)
            print(f"  ok sync={us} mask={um}: worst={r['worst']:.3f} det-AUROC={r['bitmatch']['auroc']:.3f}")
    print("smoke test passed.")


if __name__ == "__main__":
    smoke_test_sync()
