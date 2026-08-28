"""Benchmark image watermarks (HiDDeN / MBRS / HELIX) under ONE common protocol on a folder of images.

Fair comparison = every method run through the SAME real attacks on the SAME images. HELIX runs live from
its checkpoint; HiDDeN and MBRS run live too IF you pass their checkpoints (wrap them in the adapter interface
below). Any method not provided is shown from its published reference (clearly marked), not re-run.

    python benchmark_watermarks.py --images data_val --helix-ckpt runs/helix_learned_final/best.pt
    python benchmark_watermarks.py --images my_folder --size 512 \
        --helix-ckpt runs/helix_learned_final/best.pt --hidden-ckpt hidden.pt --mbrs-ckpt mbrs.pt

Outputs: a comparison table (per-attack bit-accuracy + fidelity + capacity), a CSV, and a bar chart.
Model interface (to add a method): a class with .name, .msg_bits, .open_source,
    .embed(x[1,3,H,W] in [0,1], m[1,L]) -> watermarked ;  .extract(x) -> bits[1,L].
"""
import argparse, glob, io, os
from dataclasses import fields
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================== real, method-agnostic attacks
def _to_pil(x):
    return Image.fromarray((x[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))

def _from_pil(im):
    return torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

def at_identity(x): return x

def at_jpeg(x, q=50):
    buf = io.BytesIO(); _to_pil(x).save(buf, format="JPEG", quality=q); buf.seek(0)
    return _from_pil(Image.open(buf).convert("RGB"))

def at_blur(x, sigma=1.5):
    r = int(2 * sigma) | 1
    xx = torch.arange(r, device=x.device) - r // 2
    g = torch.exp(-(xx ** 2) / (2 * sigma ** 2)); g = (g / g.sum())
    k = (g[:, None] * g[None, :]).expand(3, 1, r, r)
    return F.conv2d(x, k, padding=r // 2, groups=3).clamp(0, 1)

def at_noise(x, std=0.05):
    return (x + std * torch.randn_like(x)).clamp(0, 1)

def at_resize(x, f=0.5):
    H, W = x.shape[2:]
    d = F.interpolate(x, scale_factor=f, mode="bilinear", align_corners=False)
    return F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False).clamp(0, 1)

def at_crop(x, keep=0.7):
    H, W = x.shape[2:]; ch, cw = int(H * keep), int(W * keep)
    t, l = (H - ch) // 2, (W - cw) // 2
    return F.interpolate(x[:, :, t:t + ch, l:l + cw], size=(H, W), mode="bilinear", align_corners=False)

def at_rotate(x, deg=5):
    return _from_pil(_to_pil(x).rotate(deg, resample=Image.BILINEAR, fillcolor=(127, 127, 127)))

ATTACKS = {"clean": at_identity, "jpeg50": lambda x: at_jpeg(x, 50), "jpeg30": lambda x: at_jpeg(x, 30),
           "blur": lambda x: at_blur(x, 1.5), "noise": lambda x: at_noise(x, 0.05),
           "resize0.5": lambda x: at_resize(x, 0.5), "crop0.7": lambda x: at_crop(x, 0.7),
           "rotate5": lambda x: at_rotate(x, 5)}


# ============================================================== fidelity metrics
def psnr(a, b): return 10 * np.log10(1.0 / (F.mse_loss(a, b).item() + 1e-12))

def ssim(x, y, ws=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    ch = x.size(1); c = torch.arange(ws, device=x.device, dtype=x.dtype) - ws // 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(ch, 1, ws, ws).contiguous(); p = ws // 2
    mx = F.conv2d(x, w, padding=p, groups=ch); my = F.conv2d(y, w, padding=p, groups=ch)
    sx = F.conv2d(x * x, w, padding=p, groups=ch) - mx * mx
    sy = F.conv2d(y * y, w, padding=p, groups=ch) - my * my
    sxy = F.conv2d(x * y, w, padding=p, groups=ch) - mx * my
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sx + sy + C2))).mean().item()


# ============================================================== model adapters
class HelixModel:
    name = "HELIX (ours, open)"; open_source = True
    def __init__(self, ckpt):
        from helix_learned_train import Config, Encoder, Extractor
        c = torch.load(ckpt, map_location=DEVICE)
        cfg = Config(**{k: v for k, v in c["cfg"].items() if k in {f.name for f in fields(Config)}})
        self.enc, self.ext = Encoder(cfg).to(DEVICE), Extractor(cfg).to(DEVICE)
        self.enc.load_state_dict(c["enc"]); self.ext.load_state_dict(c["ext"])
        self.enc.eval(); self.ext.eval(); self.msg_bits = cfg.msg_bits
    @torch.no_grad()
    def embed(self, x, m): return self.enc(x, m)
    @torch.no_grad()
    def extract(self, x): return (torch.sigmoid(self.ext(x)) > 0.5).float()

class BaselineModel:
    """Loads a HiDDeN or MBRS checkpoint trained by baselines.py (shared WMEncoder/WMDecoder)."""
    def __init__(self, ckpt, name):
        from baselines import BCfg, WMEncoder, WMDecoder
        c = torch.load(ckpt, map_location=DEVICE)
        cfg = BCfg(**{k: v for k, v in c["cfg"].items() if k in {f.name for f in fields(BCfg)}})
        self.enc, self.dec = WMEncoder(cfg).to(DEVICE), WMDecoder(cfg).to(DEVICE)
        self.enc.load_state_dict(c["enc"]); self.dec.load_state_dict(c["dec"])
        self.enc.eval(); self.dec.eval()
        self.msg_bits = cfg.msg_bits; self.name = name; self.open_source = True
    @torch.no_grad()
    def embed(self, x, m): return self.enc(x, m)
    @torch.no_grad()
    def extract(self, x): return (torch.sigmoid(self.dec(x)) > 0.5).float()

# Published reference (NOT re-run here; shown only when a live checkpoint is absent). Cite in the paper.
REFERENCE = {
    "HiDDeN [Zhu'18]": {"bits": 30, "psnr": "~33", "note": "moderate robustness; run --hidden-ckpt for live"},
    "MBRS [Jia'21]":   {"bits": 256, "psnr": "~36", "note": "strong JPEG focus; run --mbrs-ckpt for live"},
}


# ============================================================== benchmark
def load_img(p, size):
    im = Image.open(p).convert("RGB")
    if size and size > 0: im = im.resize((size, size), Image.LANCZOS)
    else:
        W, H = im.size; r = lambda v: max(64, (v // 8) * 8); im = im.resize((r(W), r(H)), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

@torch.no_grad()
def bench(model, paths, size, draws=3, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    acc = {a: [] for a in ATTACKS}; ps, ss = [], []
    for p in paths:
        x = load_img(p, size)
        for _ in range(draws):
            m = (torch.rand(1, model.msg_bits, generator=g, device=DEVICE) > 0.5).float()
            wm = model.embed(x, m)
            ps.append(psnr(wm, x)); ss.append(ssim(wm, x))
            for a, fn in ATTACKS.items():
                acc[a].append((model.extract(fn(wm)) == m).float().mean().item())
    return {"per_attack": {a: float(np.mean(v)) for a, v in acc.items()},
            "psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)),
            "bits": model.msg_bits, "open": model.open_source, "name": model.name}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of images (or a glob)")
    ap.add_argument("--helix-ckpt", default=None)
    ap.add_argument("--hidden-ckpt", default=None)
    ap.add_argument("--mbrs-ckpt", default=None)
    ap.add_argument("--size", type=int, default=0, help="0 = native; else square-resize")
    ap.add_argument("--draws", type=int, default=3, help="random messages per image")
    ap.add_argument("--out", default="benchmark")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.images, "*")) if os.path.isdir(args.images) else glob.glob(args.images))
    paths = [p for p in paths if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))]
    assert paths, f"no images found in {args.images}"
    print(f"[benchmark] {len(paths)} images | size={'native' if args.size==0 else args.size} | draws={args.draws}")

    results = []
    if args.hidden_ckpt: results.append(bench(BaselineModel(args.hidden_ckpt, "HiDDeN"), paths, args.size, args.draws))
    if args.mbrs_ckpt:   results.append(bench(BaselineModel(args.mbrs_ckpt, "MBRS"),     paths, args.size, args.draws))
    if args.helix_ckpt:  results.append(bench(HelixModel(args.helix_ckpt),               paths, args.size, args.draws))

    # ---- print comparison table ----
    atk = list(ATTACKS)
    print("\n" + "=" * (22 + 9 * len(atk)))
    hdr = f"{'method':<22}{'bits':>5}{'PSNR':>6}{'SSIM':>6}  " + "".join(f"{a:>9}" for a in atk)
    print(hdr); print("-" * len(hdr))
    for r in results:
        row = f"{r['name']:<22}{r['bits']:>5}{r['psnr']:>6.1f}{r['ssim']:>6.3f}  " + \
              "".join(f"{r['per_attack'][a]:>9.3f}" for a in atk)
        print(row)
    for name, ref in REFERENCE.items():
        if (name.startswith("HiDDeN") and args.hidden_ckpt) or (name.startswith("MBRS") and args.mbrs_ckpt):
            continue
        print(f"{name:<22}{ref['bits']:>5}{ref['psnr']:>6}{'--':>6}  {'(reference: '+ref['note']+')'}")
    print("=" * len(hdr))
    print("Live rows are measured on YOUR images under identical attacks; reference rows are published values,\n"
          "not re-run. Pass --hidden-ckpt / --mbrs-ckpt to replace them with live measurements.")

    # ---- CSV ----
    with open(f"{args.out}.csv", "w") as fcsv:
        fcsv.write("method,bits,psnr,ssim," + ",".join(atk) + "\n")
        for r in results:
            fcsv.write(f"{r['name']},{r['bits']},{r['psnr']:.2f},{r['ssim']:.3f}," +
                       ",".join(f"{r['per_attack'][a]:.3f}" for a in atk) + "\n")
    print(f"\nsaved {args.out}.csv")

    # ---- bar chart ----
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 3.6)); x = np.arange(len(atk)); w = 0.8 / max(1, len(results))
        for i, r in enumerate(results):
            ax.bar(x + i * w, [r["per_attack"][a] for a in atk], w, label=r["name"], edgecolor="black", lw=0.4)
        ax.set_xticks(x + w * (len(results) - 1) / 2); ax.set_xticklabels(atk, rotation=20, ha="right")
        ax.set_ylim(0.4, 1.02); ax.axhline(0.5, ls=":", c="gray"); ax.set_ylabel("bit-accuracy")
        ax.set_title("Watermark robustness under common attacks"); ax.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(f"{args.out}.png", dpi=150); print(f"saved {args.out}.png")
    except Exception as e:
        print("chart skipped:", e)


if __name__ == "__main__":
    main()
