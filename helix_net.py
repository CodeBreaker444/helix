#!/usr/bin/env python3
"""
helix_net.py -- HELIX-Net: a *new* watermark architecture (vs the HiDDeN-class baseline in
helix_learned_train.py). Three innovations, each motivated by a HELIX-specific need, and each a
config TOGGLE so you can ablate them cleanly (turn one off -> measure the drop -> fill the ablation table):

  (1) use_content   : content-conditioned payload injection (FiLM from a frozen content code).
                      -> makes content-entanglement ARCHITECTURAL (the thing "HELIX" means), and trains a
                         forgery-resistant validity head against content-mismatched watermarks.
  (2) use_freq      : dual-branch encoder = spatial (local, high-capacity) + frequency (global, low-freq,
                      band-limited -> survives crop). Directly targets crop / partial-visibility robustness.
  (3) use_confidence: confidence-aware multi-scale extractor with TWO heads (payload bits + validity score).
                      -> the learned analogue of HELIX's two-factor (presence + MAC) gate; fail-closed.

Reuses the tested augmentation layer + data + utils from helix_learned_train.py (so crop/cutout/fragment
training is identical and comparable). Detection stays a single fast forward pass (no inversion).

Run `smoke_test_net()` first (verifies the whole pipeline in seconds), then `train_net(NetConfig(...))`.
Ablation: train with use_content/use_freq/use_confidence each toggled off and compare the eval tables.
"""
import os, time, math, random
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helix_learned_train import Augment, make_loader, rand_msg, psnr, set_seed, ConvBNReLU

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================== config (with ablation toggles)
@dataclass
class NetConfig:
    msg_bits: int = 64
    img_size: int = 128
    enc_hidden: int = 64
    dec_hidden: int = 48
    res_scale: float = 6.0           # /255 after tanh; 2=too faint to learn, 6-8 works
    freq_scale: float = 4.0          # strength of the global frequency residual (/255 after tanh); 1 too faint
    content_dim: int = 32            # content-code dimensionality (stand-in for CLIP-LSH)
    kf: int = 12                     # low-frequency block size (per side) for the frequency branch
    crop_scale: tuple = (0.15, 1.0)  # aggressive RandomResizedCrop area range
    crop_ratio: tuple = (0.75, 1.333)
    batch: int = 16
    epochs: int = 300
    lr: float = 2e-4
    img_loss_w: float = 1.5
    msg_loss_w: float = 1.0
    conf_loss_w: float = 0.5
    eval_every: int = 10
    target_bitacc: float = 0.97
    target_psnr: float = 33.0
    # ablation switches:
    use_content: bool = True
    use_freq: bool = True
    use_confidence: bool = True
    data_dir: str = ""            # training images (ImageFolder)
    val_dir: str = ""             # HELD-OUT eval images; empty -> falls back to data_dir (with a warning)
    out_dir: str = "runs/helix_net"
    resume: str = ""              # path to a .pt checkpoint to warm-start from (fine-tuning); empty = fresh
    amp: bool = True
    num_workers: int = 2
    seed: int = 0


# ============================================================== content code (frozen, deterministic)
class ContentCoder(nn.Module):
    """A fixed, frozen descriptor of image content (stand-in for a CLIP-LSH; swap in CLIP for deployment).
    Deterministic -> the same image always yields the same content code, so the extractor can recompute it."""
    def __init__(self, dim=32, grid=16, seed=1234):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("W", torch.randn(dim, 3 * grid * grid, generator=g))
        self.grid = grid
    @torch.no_grad()
    def forward(self, x):
        d = F.adaptive_avg_pool2d(x, self.grid).flatten(1)     # (B, 3*grid*grid)
        return torch.tanh(F.linear(d, self.W))                 # (B, dim)


class FiLM(nn.Module):
    """Feature-wise linear modulation: condition feature maps on the content code c."""
    def __init__(self, dim, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, ch), nn.ReLU(inplace=True), nn.Linear(ch, 2 * ch))
    def forward(self, feat, c):
        g, b = self.net(c).chunk(2, dim=1)
        return feat * (1 + g[:, :, None, None]) + b[:, :, None, None]


# ============================================================== frequency branch
class FreqEmbed(nn.Module):
    """payload -> a band-limited (low-frequency) global residual via rfft. Survives crop better than texture."""
    def __init__(self, msg_bits, kf=12, scale=1.0):
        super().__init__()
        self.kf, self.scale = kf, scale
        self.to_coeff = nn.Linear(msg_bits, 3 * kf * kf * 2)   # real+imag, 3 channels, low-freq block
    def forward(self, m, H, W):
        B = m.size(0); kf = self.kf
        with torch.cuda.amp.autocast(enabled=False):           # FFT / view_as_complex need float32
            c = torch.tanh(self.to_coeff(m.float())).view(B, 3, kf, kf, 2).contiguous()
            coeff = torch.view_as_complex(c)                   # (B,3,kf,kf) complex
            spec = torch.zeros(B, 3, H, W // 2 + 1, dtype=torch.complex64, device=m.device)
            spec[:, :, :kf, :kf] = coeff
            res = torch.fft.irfft2(spec, s=(H, W))             # (B,3,H,W) real low-freq residual
        return res * (self.scale / 255.0)

class FreqRead(nn.Module):
    """read the low-frequency block of the image spectrum -> a feature for the extractor.
    Resizes to a fixed reference size first, so it works on ANY input size (incl. small crops/fragments)."""
    def __init__(self, kf, out, ref=64):
        super().__init__()
        self.kf, self.ref = kf, max(ref, 2 * kf)
        self.mlp = nn.Sequential(nn.Linear(3 * kf * kf, out), nn.ReLU(inplace=True))
    def forward(self, x):
        with torch.cuda.amp.autocast(enabled=False):           # FFT needs float32
            x = x.float()
            if x.shape[-1] != self.ref or x.shape[-2] != self.ref:
                x = F.interpolate(x, size=(self.ref, self.ref), mode="bilinear", align_corners=False)
            X = torch.fft.rfft2(x)                             # (B,3,ref,ref//2+1) complex
            low = X[:, :, :self.kf, :self.kf].abs().flatten(1) # (B, 3*kf*kf)
            return self.mlp(low)


# ============================================================== encoder (dual-branch + content-conditioned)
class HelixNetEncoder(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        h, L = cfg.enc_hidden, cfg.msg_bits
        self.cfg = cfg
        self.pre = ConvBNReLU(3, h)
        self.body = nn.ModuleList([ConvBNReLU(h, h) for _ in range(3)])
        self.film = nn.ModuleList([FiLM(cfg.content_dim, h) for _ in range(3)]) if cfg.use_content else None
        self.after = nn.Sequential(ConvBNReLU(h + L + 3, h), ConvBNReLU(h, h))
        self.out = nn.Conv2d(h, 3, 1)
        self.freq = FreqEmbed(L, cfg.kf, cfg.freq_scale) if cfg.use_freq else None
        self.res_scale = cfg.res_scale; self.L = L
    def forward(self, x, m, c):
        feat = self.pre(x)
        for i, blk in enumerate(self.body):
            feat = blk(feat)
            if self.film is not None:
                feat = self.film[i](feat, c)                   # content-conditioned injection
        B, _, H, W = x.shape
        msg_map = m.view(B, self.L, 1, 1).expand(B, self.L, H, W)
        feat = self.after(torch.cat([feat, msg_map, x], dim=1))
        res = torch.tanh(self.out(feat)) * (self.res_scale / 255.0)     # local spatial residual
        if self.freq is not None:
            res = res + self.freq(m, H, W).to(res.dtype)       # + global frequency residual (dtype-safe)
        return torch.clamp(x + res, 0.0, 1.0)


# ============================================================== extractor (multi-scale + 2 heads)
class HelixNetExtractor(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        h = cfg.dec_hidden; self.cfg = cfg
        self.s1 = ConvBNReLU(3, h)
        self.s2 = ConvBNReLU(h, h, s=2)
        self.s3 = ConvBNReLU(h, 2 * h, s=2)
        self.s4 = ConvBNReLU(2 * h, 2 * h, s=2)
        self.s5 = ConvBNReLU(2 * h, 2 * h, s=2)
        pooled = 2 * h + 2 * h + 2 * h                         # multi-scale fusion: gap(s3)+gap(s4)+gap(s5), each 2h
        self.freq = FreqRead(cfg.kf, 2 * h) if cfg.use_freq else None
        feat_dim = pooled + (2 * h if cfg.use_freq else 0)
        self.payload = nn.Linear(feat_dim, cfg.msg_bits)
        self.coder = ContentCoder(cfg.content_dim) if cfg.use_confidence else None
        self.validity = nn.Sequential(
            nn.Linear(feat_dim + cfg.content_dim, h), nn.ReLU(inplace=True), nn.Linear(h, 1)
        ) if cfg.use_confidence else None
    def _feat(self, x):
        f1 = self.s1(x); f2 = self.s2(f1); f3 = self.s3(f2); f4 = self.s4(f3); f5 = self.s5(f4)
        g = lambda t: F.adaptive_avg_pool2d(t, 1).flatten(1)
        feat = torch.cat([g(f3), g(f4), g(f5)], dim=1)         # multi-scale
        if self.freq is not None:
            feat = torch.cat([feat, self.freq(x).to(feat.dtype)], dim=1)   # dtype-safe under AMP
        return feat
    def forward(self, x, return_validity=False):
        feat = self._feat(x)
        bits = self.payload(feat)
        if return_validity and self.validity is not None:
            c = self.coder(x)                                  # recompute content from the SUSPECT image
            v = self.validity(torch.cat([feat, c], dim=1))
            return bits, v
        return bits, None


# ============================================================== build / train / eval
def build(cfg: NetConfig):
    set_seed(cfg.seed)
    enc, ext, coder = HelixNetEncoder(cfg).to(DEVICE), HelixNetExtractor(cfg).to(DEVICE), ContentCoder(cfg.content_dim).to(DEVICE)
    pe = sum(p.numel() for p in enc.parameters()); px = sum(p.numel() for p in ext.parameters())
    print(f"[HELIX-Net] encoder {pe/1e6:.2f}M | extractor {px/1e6:.2f}M | "
          f"content={cfg.use_content} freq={cfg.use_freq} confidence={cfg.use_confidence}")
    return enc, ext, coder


# ---- detection metrics for the validity head ----
def _auroc(pos, neg):                                      # Mann-Whitney U (= AUROC), tie-corrected
    p, n = pos.reshape(-1, 1), neg.reshape(1, -1)
    return ((p > n).float().mean() + 0.5 * (p == n).float().mean()).item()

def _rates(pos, neg, thr=0.5):                             # at a fixed decision threshold
    fpr = (neg > thr).float().mean().item()                # negatives accepted (false positive)
    fnr = (pos <= thr).float().mean().item()               # positives rejected (false negative)
    return fpr, fnr

def _tpr_at_fpr(pos, neg, target_fpr=0.01):
    thr = torch.quantile(neg, 1.0 - target_fpr)            # threshold giving ~target_fpr on negatives
    return (pos > thr).float().mean().item(), float(thr)


@torch.no_grad()
def evaluate(enc, ext, coder, aug, cfg, val_batches, draws=5):
    """Low-noise eval. Per-aug bit-accuracy is averaged over ALL val batches AND `draws` random
    augmentation draws; validity metrics (AUROC / FPR / FNR / forgery-acceptance / TPR@1%FPR) are
    accumulated over all batches. `val_batches`: list of (B,3,H,W) tensors."""
    enc.eval(); ext.eval()
    x0 = val_batches[0].to(DEVICE); m0 = rand_msg(x0.size(0), cfg.msg_bits, DEVICE); c0 = coder(x0)
    wm0 = enc(x0, m0, c0); fid = psnr(wm0, x0)
    t = time.time(); _ = ext(wm0)
    if DEVICE == "cuda": torch.cuda.synchronize()
    ms = (time.time() - t) * 1000 / x0.size(0)
    acc = {op: [] for op in Augment.OPS}
    for xb in val_batches:
        x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); wm = enc(x, m, coder(x))
        for op in Augment.OPS:
            n = 1 if op == "identity" else draws
            for _ in range(n):
                pred = (torch.sigmoid(ext(aug.apply(wm, op))[0]) > 0.5).float()
                acc[op].append((pred == m).float().mean().item())
    rows = {op: float(np.mean(v)) for op, v in acc.items()}
    worst = min(rows.values())

    # ---- payload bit-match detection (standard, works without a learned head) ----
    # statistic = #bits the decode agrees with the CLAIMED message m.
    #   watermarked image -> ~msg_bits (near all bits match);  clean image -> ~msg_bits/2 (chance).
    POSm, NEGm = [], []
    for xb in val_batches:
        x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); wm = enc(x, m, coder(x))
        pb = (torch.sigmoid(ext(wm)[0]) > 0.5).float()
        cb = (torch.sigmoid(ext(x)[0]) > 0.5).float()
        POSm.append((pb == m).float().sum(1))                     # watermarked, claim m
        NEGm.append((cb == m).float().sum(1))                     # clean, same claim m
    posm, negm = torch.cat(POSm), torch.cat(NEGm)
    bm_tpr1, _ = _tpr_at_fpr(posm, negm, 0.01)
    bitmatch = {"auroc": _auroc(posm, negm), "tpr@1%fpr": bm_tpr1,
                "pos_bits": posm.mean().item(), "neg_bits": negm.mean().item(), "n_bits": cfg.msg_bits}

    val = None
    if cfg.use_confidence:
        POS, CLEAN, FORGE = [], [], []
        for xb in val_batches:
            x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); c = coder(x)
            wm = enc(x, m, c); wf = enc(x, m, torch.roll(c, 1, 0))     # content-mismatch forgery
            POS.append(torch.sigmoid(ext(wm, return_validity=True)[1]).flatten())
            CLEAN.append(torch.sigmoid(ext(x, return_validity=True)[1]).flatten())
            FORGE.append(torch.sigmoid(ext(wf, return_validity=True)[1]).flatten())
        pos, clean, forge = torch.cat(POS), torch.cat(CLEAN), torch.cat(FORGE)
        neg = torch.cat([clean, forge])
        fpr, fnr = _rates(pos, neg, 0.5)
        tpr1, thr1 = _tpr_at_fpr(pos, neg, 0.01)
        val = {"n_pos": pos.numel(), "n_neg": neg.numel(),
               "auroc": _auroc(pos, neg),
               "fpr@0.5": fpr, "fnr@0.5": fnr,
               "forgery_accept@0.5": (forge > 0.5).float().mean().item(),   # security-critical
               "clean_accept@0.5": (clean > 0.5).float().mean().item(),
               "tpr@1%fpr": tpr1}
    good = (worst >= cfg.target_bitacc) and (fid >= cfg.target_psnr) and (bitmatch["auroc"] >= 0.99)
    enc.train(); ext.train()
    return {"psnr": fid, "ms_per_img": ms, "bitacc": rows, "worst": worst, "good": good,
            "bitmatch": bitmatch, "val": val}


def _print_eval(epoch, r):
    print(f"\n[eval @ {epoch}]  PSNR={r['psnr']:.1f}  detect={r['ms_per_img']:.2f} ms/img  "
          f"worst-bitacc={r['worst']:.3f}   {'>>> GOOD' if r['good'] else 'not yet'}")
    print("   bitacc: " + "  ".join(f"{k}:{v:.3f}" for k, v in r["bitacc"].items()))
    b = r.get("bitmatch")
    if b is not None:
        print(f"   detection (bit-match): AUROC={b['auroc']:.3f}  TPR@1%FPR={b['tpr@1%fpr']:.3f}  "
              f"(wm {b['pos_bits']:.1f} vs clean {b['neg_bits']:.1f} of {b['n_bits']} bits match)")
    v = r["val"]
    if v is not None:
        print(f"   validity (n_pos={v['n_pos']}, n_neg={v['n_neg']}): AUROC={v['auroc']:.3f}  "
              f"FPR@0.5={v['fpr@0.5']:.3f}  FNR@0.5={v['fnr@0.5']:.3f}  "
              f"TPR@1%FPR={v['tpr@1%fpr']:.3f}  forgery-accept={v['forgery_accept@0.5']:.3f}  "
              f"clean-accept={v['clean_accept@0.5']:.3f}")


def train_net(cfg=NetConfig()):
    os.makedirs(cfg.out_dir, exist_ok=True)
    enc, ext, coder = build(cfg)
    if getattr(cfg, "resume", "") and os.path.exists(cfg.resume):
        ck = torch.load(cfg.resume, map_location=DEVICE)
        enc.load_state_dict(ck["enc"]); ext.load_state_dict(ck["ext"])
        print(f"[resume] warm-started from {cfg.resume} (fine-tuning)")
    aug = Augment(cfg.crop_scale, cfg.crop_ratio).to(DEVICE)
    opt = torch.optim.Adam(list(enc.parameters()) + list(ext.parameters()), lr=cfg.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and DEVICE == "cuda"))
    loader = make_loader(cfg, train=True)
    vl = make_loader(cfg, train=False)
    val_batches = [b[0] for i, b in enumerate(vl) if i < 8]   # ~8 batches -> meaningful FPR/FNR/AUROC counts
    best = -1.0
    for epoch in range(cfg.epochs):
        enc.train(); ext.train(); t0 = time.time(); ml = il = cl = 0.0; nb = 0
        for batch in loader:
            x = batch[0].to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); c = coder(x)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.amp and DEVICE == "cuda")):
                wm = enc(x, m, c)
                att = aug.random_apply(wm)
                bits, _ = ext(att)
                loss_msg = F.binary_cross_entropy_with_logits(bits, m)
                loss_img = F.mse_loss(wm, x)
                loss = cfg.msg_loss_w * loss_msg + cfg.img_loss_w * loss_img
                loss_conf = torch.tensor(0.0, device=DEVICE)
                if cfg.use_confidence:
                    _, v_pos = ext(wm, return_validity=True)                 # genuine -> 1
                    _, v_clean = ext(x, return_validity=True)                # unwatermarked -> 0
                    wm_forge = enc(x, m, torch.roll(c, 1, 0))                # content-mismatch -> 0
                    _, v_forge = ext(wm_forge, return_validity=True)
                    ones, zeros = torch.ones_like(v_pos), torch.zeros_like(v_pos)
                    loss_conf = (F.binary_cross_entropy_with_logits(v_pos, ones)
                                 + F.binary_cross_entropy_with_logits(v_clean, zeros)
                                 + F.binary_cross_entropy_with_logits(v_forge, zeros)) / 3.0
                    loss = loss + cfg.conf_loss_w * loss_conf
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ml += loss_msg.item(); il += loss_img.item(); cl += float(loss_conf); nb += 1
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            r = evaluate(enc, ext, coder, aug, cfg, val_batches)
            print(f"epoch {epoch:3d}  msg={ml/nb:.4f} img={il/nb:.4f} conf={cl/nb:.4f} ({time.time()-t0:.1f}s)", end="")
            _print_eval(epoch, r)
            ck = {"enc": enc.state_dict(), "ext": ext.state_dict(), "cfg": cfg.__dict__, "eval": r}
            torch.save(ck, os.path.join(cfg.out_dir, "last.pt"))
            auroc = r["bitmatch"]["auroc"]                    # payload-based detection (reliable)
            score = r["worst"] + 0.01 * r["psnr"] + 0.1 * auroc
            if score > best:
                best = score; torch.save(ck, os.path.join(cfg.out_dir, "best.pt"))
                print(f"   * best (worst-bitacc {r['worst']:.3f}, det-AUROC {auroc:.3f})")
            if r["good"]:
                print("   targets reached; you can stop.")
    print("done. best:", os.path.join(cfg.out_dir, "best.pt"))


@torch.no_grad()
def detect_net(ext, image_chw_01, return_validity=True):
    """Fast detection: returns (bits np.uint8, validity_prob or None). Single forward pass, no inversion."""
    ext.eval(); x = image_chw_01.unsqueeze(0).to(next(ext.parameters()).device)
    bits, v = ext(x, return_validity=return_validity)
    b = (torch.sigmoid(bits) > 0.5).cpu().numpy().astype("uint8")[0]
    p = torch.sigmoid(v).item() if v is not None else None
    return b, p


# ============================================================== smoke test (RUN FIRST)
def smoke_test_net():
    print("=== HELIX-Net SMOKE TEST (tiny, CPU-ok) ===")
    for toggles in [(True, True, True), (False, True, True), (True, False, True), (True, True, False)]:
        uc, uf, ucf = toggles
        cfg = NetConfig(msg_bits=16, img_size=32, batch=4, enc_hidden=16, dec_hidden=16, kf=4,
                        content_dim=16, use_content=uc, use_freq=uf, use_confidence=ucf, amp=False)
        enc, ext, coder = build(cfg); aug = Augment(cfg.crop_scale, cfg.crop_ratio).to(DEVICE)
        opt = torch.optim.Adam(list(enc.parameters()) + list(ext.parameters()), lr=1e-3)
        x = torch.rand(cfg.batch, 3, cfg.img_size, cfg.img_size, device=DEVICE)
        for _ in range(2):
            m = rand_msg(cfg.batch, cfg.msg_bits, DEVICE); c = coder(x)
            wm = enc(x, m, c); bits, _ = ext(aug.random_apply(wm))
            loss = F.binary_cross_entropy_with_logits(bits, m) + F.mse_loss(wm, x)
            if cfg.use_confidence:
                _, v = ext(wm, return_validity=True); loss = loss + F.binary_cross_entropy_with_logits(v, torch.ones_like(v))
            opt.zero_grad(); loss.backward(); opt.step()
        r = evaluate(enc, ext, coder, aug, cfg, [x.cpu(), x.cpu()])   # list of batches
        assert all(np.isfinite(v) for v in r["bitacc"].values())
        if cfg.use_confidence:
            assert r["val"] is not None and 0.0 <= r["val"]["auroc"] <= 1.0, "validity metrics broken"
        assert wm.shape == x.shape
        print(f"  ok: content={uc} freq={uf} confidence={ucf}  (all augs run; detect {r['ms_per_img']:.2f} ms/img)")
    print("=== ALL ABLATION CONFIGS PASS — safe to run train_net() ===\n")
    return True


if __name__ == "__main__":
    smoke_test_net()
    # train_net(NetConfig())                        # full HELIX-Net
    # train_net(NetConfig(use_content=False))       # ablation: no content-conditioning
    # train_net(NetConfig(use_freq=False))          # ablation: no frequency branch (expect crop drop)
    # train_net(NetConfig(use_confidence=False))    # ablation: no validity head
