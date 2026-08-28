"""Faithful re-implementations of HiDDeN and MBRS baselines, in the SAME framework as HELIX, so all three
can be trained on the identical split and benchmarked live under identical real attacks (benchmark_watermarks.py).

Each baseline keeps its method's DEFINING recipe:
  * HiDDeN [Zhu et al., ECCV'18]: encoder(no residual cap) + decoder + a GAN discriminator (adversarial
    realism) + the HiDDeN noise layer {identity, crop, cropout, dropout, gaussian}. Fidelity is controlled by
    an L2 + adversarial loss, NOT a hard residual cap (this is the key contrast with HELIX).
  * MBRS [Jia et al., ACM MM'21]: encoder + decoder trained with the mini-batch of REAL and SIMULATED JPEG --
    half of every batch passes through true (non-differentiable, straight-through) JPEG, half through the
    differentiable block-DCT JPEG. This JPEG-focused mini-batch is MBRS's contribution.

Shared conv encoder/decoder (comparable capacity to HELIX) isolate the training recipe as the difference.
Reuses ConvBNReLU / make_loader / rand_msg / psnr / set_seed / Augment from helix_learned_train.

    python baselines.py --method hidden --data data --val data_val --epochs 200 --out runs/hidden
    python baselines.py --method mbrs   --data data --val data_val --epochs 200 --out runs/mbrs
    python baselines.py --smoke
Checkpoints save {enc, dec, cfg, method} and load via the adapters in benchmark_watermarks.py.
"""
import os, io, sys, time, math, random, argparse, datetime, traceback
from dataclasses import dataclass, field, asdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from helix_learned_train import ConvBNReLU, make_loader, rand_msg, psnr, set_seed, Augment

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================== logging (tee stdout -> timestamped file)
class _Tee:
    def __init__(self, path):
        self.file = open(path, "a", buffering=1); self.stdout = sys.stdout
    def write(self, s): self.stdout.write(s); self.file.write(s)
    def flush(self): self.stdout.flush(); self.file.flush()
    def close(self):
        try: self.file.close()
        except Exception: pass

def start_logging(out_dir, name):
    """Tee all stdout to out_dir/logs/<name>_<timestamp>.log. Returns (tee, path)."""
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, "logs", f"{name}_{ts}.log")
    tee = _Tee(path); sys.stdout = tee
    print(f"=== run log started {ts} -> {path} ===")
    return tee, path


@dataclass
class BCfg:
    method: str = "hidden"           # "hidden" or "mbrs"
    msg_bits: int = 32
    img_size: int = 128
    h: int = 64
    epochs: int = 200
    lr: float = 1e-3
    batch: int = 16
    img_loss_w: float = 2.0          # HiDDeN/MBRS control fidelity by weight, not a hard cap (auto-tuned if psnr_control)
    msg_loss_w: float = 1.0
    adv_loss_w: float = 1e-3         # HiDDeN adversarial term (0 to disable)
    target_psnr: float = 32.0        # hold PSNR here for a fair, matched-fidelity comparison with HELIX
    psnr_control: bool = True        # auto-adjust img_loss_w each eval toward target_psnr
    eval_every: int = 10
    data_dir: str = ""
    val_dir: str = ""
    out_dir: str = "runs/baseline"
    num_workers: int = 2
    amp: bool = True
    seed: int = 0


# ============================================================== shared encoder / decoder (no hard cap)
class WMEncoder(nn.Module):
    """message-replicate + concat conv encoder; outputs an UNBOUNDED residual (fidelity via loss, not a cap)."""
    def __init__(self, cfg):
        super().__init__()
        h, L = cfg.h, cfg.msg_bits
        self.pre = nn.Sequential(ConvBNReLU(3, h), ConvBNReLU(h, h), ConvBNReLU(h, h), ConvBNReLU(h, h))
        self.after = nn.Sequential(ConvBNReLU(h + L + 3, h), nn.Conv2d(h, 3, 1))
        nn.init.zeros_(self.after[-1].weight); nn.init.zeros_(self.after[-1].bias)   # start near-identity (stable)
        self.L = L

    def forward(self, x, m):
        f = self.pre(x); B, _, H, W = x.shape
        mm = m.view(B, self.L, 1, 1).expand(B, self.L, H, W)
        res = self.after(torch.cat([f, mm, x], dim=1))         # no tanh, no /255 cap
        return torch.clamp(x + res, 0.0, 1.0)


class WMDecoder(nn.Module):
    """7-block conv decoder + global pool + linear (HiDDeN-style)."""
    def __init__(self, cfg):
        super().__init__()
        h, L = cfg.h, cfg.msg_bits
        self.body = nn.Sequential(ConvBNReLU(3, h), *[ConvBNReLU(h, h) for _ in range(6)])
        self.fc = nn.Linear(h, L)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.body(x), 1).flatten(1))


class Discriminator(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.body = nn.Sequential(ConvBNReLU(3, h), ConvBNReLU(h, h, s=2), ConvBNReLU(h, h, s=2))
        self.fc = nn.Linear(h, 1)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.body(x), 1).flatten(1))


# ============================================================== noise layers
_AUG = None
def _aug():
    global _AUG
    if _AUG is None: _AUG = Augment().to(DEVICE)
    return _AUG

def hidden_noise(cover, encoded):
    """HiDDeN noise layer: pick one of {identity, crop, cropout, dropout, gaussian, jpeg} per batch."""
    op = random.choice(["identity", "crop", "cropout", "dropout", "gaussian", "jpeg"])
    B, C, H, W = encoded.shape
    if op == "identity":
        return encoded
    if op == "crop":                                            # keep random area, resize back
        return _aug().crop(encoded, scale=(0.35, 0.85), ratio=(0.8, 1.25))
    if op == "gaussian":
        return (encoded + 0.05 * torch.randn_like(encoded)).clamp(0, 1)
    if op == "jpeg":
        return _aug().jpeg(encoded)
    # cropout / dropout mix cover and encoded via a mask
    if op == "cropout":                                         # watermark only inside a random box
        mask = torch.zeros(B, 1, H, W, device=encoded.device)
        for b in range(B):
            ch, cw = int(H * random.uniform(.4, .8)), int(W * random.uniform(.4, .8))
            t, l = random.randint(0, H - ch), random.randint(0, W - cw)
            mask[b, :, t:t + ch, l:l + cw] = 1.0
        return encoded * mask + cover * (1 - mask)
    # dropout: per-pixel keep encoded w.p. p
    keep = (torch.rand(B, 1, H, W, device=encoded.device) < 0.7).float()
    return encoded * keep + cover * (1 - keep)


def _real_jpeg_batch(x, q=50):
    """true JPEG on each image (non-differentiable); used with a straight-through estimator."""
    x = x.detach()                                             # non-differentiable op; grad handled by caller
    outs = []
    for i in range(x.size(0)):
        im = Image.fromarray((x[i].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=q); buf.seek(0)
        r = np.asarray(Image.open(buf).convert("RGB"), np.float32) / 255.0
        outs.append(torch.from_numpy(r).permute(2, 0, 1))
    return torch.stack(outs).to(x.device)

def mbrs_noise(cover, encoded):
    """MBRS mini-batch of REAL and SIMULATED JPEG. A fraction of batches pass CLEAN so the decoder also learns
    to read un-attacked images (without this the decoder is at chance on clean -- MBRS includes identity too)."""
    if random.random() < 0.3:
        return encoded                                        # clean pass (identity)
    B = encoded.size(0); half = max(1, B // 2)
    real_in = encoded[:half]
    real = real_in + (_real_jpeg_batch(real_in, q=random.choice([70, 50, 40, 30])) - real_in).detach()  # straight-through
    sim = _aug().jpeg(encoded[half:])                          # differentiable / hybrid
    return torch.cat([real, sim], dim=0)


# ============================================================== eval (common, real attacks)
@torch.no_grad()
def evaluate(enc, dec, cfg, val_batches, draws=3):
    enc.eval(); dec.eval()
    def jpeg_real(x, q):
        return _real_jpeg_batch(x, q)
    ATT = {"clean": lambda x: x, "jpeg50": lambda x: jpeg_real(x, 50), "jpeg30": lambda x: jpeg_real(x, 30),
           "blur": lambda x: _aug().blur(x), "noise": lambda x: (x + 0.05 * torch.randn_like(x)).clamp(0, 1),
           "crop0.7": lambda x: _aug().crop(x, scale=(0.7, 0.7))}
    acc = {a: [] for a in ATT}; fid = []
    x0 = val_batches[0].to(DEVICE); m0 = rand_msg(x0.size(0), cfg.msg_bits, DEVICE)
    for xb in val_batches:
        x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); wm = enc(x, m)
        fid.append(psnr(wm, x))
        for a, fn in ATT.items():
            pred = (torch.sigmoid(dec(fn(wm))) > 0.5).float()
            acc[a].append((pred == m).float().mean().item())
    enc.train(); dec.train()
    return {"psnr": float(np.mean(fid)), "acc": {a: float(np.mean(v)) for a, v in acc.items()}}


# ============================================================== train
def train_baseline(cfg: BCfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    tee, logpath = start_logging(cfg.out_dir, f"train_{cfg.method}")
    try:
        print(f"[config] {asdict(cfg)}")
        print(f"[device] {DEVICE}")
        _train_baseline_impl(cfg)
    except Exception:
        print("!!! training crashed:\n" + traceback.format_exc())
        raise
    finally:
        print(f"[log] full transcript: {logpath}")
        print(f"=== run log ended {datetime.datetime.now().strftime('%Y%m%d_%H%M%S')} ===")
        sys.stdout = tee.stdout; tee.close()


def _train_baseline_impl(cfg: BCfg):
    set_seed(cfg.seed)
    enc, dec = WMEncoder(cfg).to(DEVICE), WMDecoder(cfg).to(DEVICE)
    disc = Discriminator(cfg.h).to(DEVICE) if (cfg.method == "hidden" and cfg.adv_loss_w > 0) else None
    print(f"[{cfg.method}] enc {sum(p.numel() for p in enc.parameters())/1e6:.2f}M | "
          f"dec {sum(p.numel() for p in dec.parameters())/1e6:.2f}M | adversarial={disc is not None}")
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=cfg.lr)
    optd = torch.optim.Adam(disc.parameters(), lr=cfg.lr) if disc else None
    loader, vl = make_loader(cfg, True), make_loader(cfg, False)
    val_batches = [b[0] for i, b in enumerate(vl) if i < 8]
    noise = hidden_noise if cfg.method == "hidden" else mbrs_noise

    best = -1.0; img_w = cfg.img_loss_w
    for epoch in range(cfg.epochs):
        enc.train(); dec.train(); t0 = time.time(); ml = il = 0.0; nb = 0
        for batch in loader:
            x = batch[0].to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE)
            wm = enc(x, m)
            att = noise(x, wm)
            logits = dec(att)
            loss_msg = F.binary_cross_entropy_with_logits(logits, m)
            loss_img = F.mse_loss(wm, x)
            loss = cfg.msg_loss_w * loss_msg + img_w * loss_img
            if disc is not None:                               # encoder fools discriminator
                loss = loss + cfg.adv_loss_w * F.binary_cross_entropy_with_logits(
                    disc(wm), torch.ones(x.size(0), 1, device=DEVICE))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if disc is not None:                               # train discriminator
                optd.zero_grad(set_to_none=True)
                ld = F.binary_cross_entropy_with_logits(disc(x), torch.ones(x.size(0), 1, device=DEVICE)) + \
                     F.binary_cross_entropy_with_logits(disc(wm.detach()), torch.zeros(x.size(0), 1, device=DEVICE))
                ld.backward(); optd.step()
            ml += loss_msg.item(); il += loss_img.item(); nb += 1
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            r = evaluate(enc, dec, cfg, val_batches); nb = max(nb, 1)
            worst = min(r["acc"].values())
            print(f"epoch {epoch:3d} msg={ml/nb:.4f} img={il/nb:.5f} ({time.time()-t0:.1f}s)  "
                  f"PSNR={r['psnr']:.1f}  worst={worst:.3f}  " +
                  " ".join(f"{a}:{v:.3f}" for a, v in r["acc"].items()))
            ck = {"enc": enc.state_dict(), "dec": dec.state_dict(), "cfg": asdict(cfg), "method": cfg.method}
            torch.save(ck, os.path.join(cfg.out_dir, "last.pt"))
            # only eligible for "best" once PSNR is at the target (fair matched-fidelity comparison)
            eligible = (not cfg.psnr_control) or (r["psnr"] >= cfg.target_psnr - 1.5)
            score = worst + 0.01 * r["psnr"]
            if eligible and score > best:
                best = score; torch.save(ck, os.path.join(cfg.out_dir, "best.pt"))
                print(f"   * best (worst {worst:.3f}, PSNR {r['psnr']:.1f})")
            if cfg.psnr_control:                               # dual update: hold PSNR at target
                err = cfg.target_psnr - r["psnr"]              # >0 => too visible => raise fidelity weight
                img_w = float(np.clip(img_w * float(np.clip(math.exp(0.1 * err), 0.5, 2.0)), 0.1, 500.0))
                print(f"   [psnr-ctrl] PSNR {r['psnr']:.1f}/{cfg.target_psnr:.0f} dB -> img_loss_w={img_w:.2f}")
    print("done. best:", os.path.join(cfg.out_dir, "best.pt"))


def smoke():
    for meth in ("hidden", "mbrs"):
        cfg = BCfg(method=meth, msg_bits=16, img_size=64, h=32)
        enc, dec = WMEncoder(cfg).to(DEVICE), WMDecoder(cfg).to(DEVICE)
        x = torch.rand(4, 3, 64, 64, device=DEVICE); m = rand_msg(4, cfg.msg_bits, DEVICE)
        wm = enc(x, m); att = (hidden_noise if meth == "hidden" else mbrs_noise)(x, wm)
        assert dec(att).shape == (4, cfg.msg_bits), meth
        print(f"  {meth}: enc {tuple(wm.shape)} -> noise {tuple(att.shape)} -> dec ok  (PSNR {psnr(wm,x):.1f})")
    print("smoke passed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["hidden", "mbrs"], default="hidden")
    ap.add_argument("--data", default="data"); ap.add_argument("--val", default="data_val")
    ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--out", default=None)
    ap.add_argument("--msg-bits", type=int, default=32); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        smoke()
    else:
        cfg = BCfg(method=a.method, data_dir=a.data, val_dir=a.val, epochs=a.epochs, msg_bits=a.msg_bits,
                   out_dir=a.out or f"runs/{a.method}")
        train_baseline(cfg)
