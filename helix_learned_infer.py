"""Load a trained helix_learned_train (lean CNN) model and inspect it on your OWN plain images.

Shows, per image: cover | watermarked | amplified residual, and prints PSNR / SSIM / max-residual and
the decode bit-accuracy. Optionally reports per-transform robustness on that single image.

Usage:
    python helix_learned_infer.py --ckpt runs/helix_learned/best.pt --images cat.png pikachu.png
    python helix_learned_infer.py --ckpt runs/helix_learned/best.pt --images cat.png --robust
    python helix_learned_infer.py --ckpt runs/helix_learned/best.pt --images *.png --amp 20 --out check.png

Notes:
  * Rebuilds the model from the checkpoint's OWN saved cfg, so architecture always matches the weights.
  * The CNN residual is hard-capped at res_scale/255 (~8/255), so it is far fainter than the uncapped INN.
"""
import argparse, glob, math
from dataclasses import fields
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from helix_learned_train import Config, Encoder, Extractor, Augment, rand_msg, psnr

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ SSIM (differentiable, no deps)
def ssim(x, y, ws=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    ch = x.size(1)
    c = torch.arange(ws, device=x.device, dtype=x.dtype) - ws // 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(ch, 1, ws, ws).contiguous()
    pad = ws // 2
    mx = F.conv2d(x, w, padding=pad, groups=ch); my = F.conv2d(y, w, padding=pad, groups=ch)
    mx2, my2, mxy = mx * mx, my * my, mx * my
    sx = F.conv2d(x * x, w, padding=pad, groups=ch) - mx2
    sy = F.conv2d(y * y, w, padding=pad, groups=ch) - my2
    sxy = F.conv2d(x * y, w, padding=pad, groups=ch) - mxy
    return (((2 * mxy + C1) * (2 * sxy + C2)) / ((mx2 + my2 + C1) * (sx + sy + C2))).mean().item()


# ------------------------------------------------------------------ load
def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location=DEVICE)
    valid = {f.name for f in fields(Config)}
    cfg = Config(**{k: v for k, v in ck["cfg"].items() if k in valid})   # arch from the checkpoint itself
    enc, ext = Encoder(cfg).to(DEVICE), Extractor(cfg).to(DEVICE)
    enc.load_state_dict(ck["enc"]); ext.load_state_dict(ck["ext"])
    enc.eval(); ext.eval()
    print(f"[loaded] {ckpt_path}  |  msg_bits={cfg.msg_bits}  img_size={cfg.img_size}  res_scale={cfg.res_scale}")
    if "eval" in ck and isinstance(ck["eval"], dict):
        print(f"[ckpt reported] worst-bitacc={ck['eval'].get('worst','?')}  PSNR={ck['eval'].get('psnr','?')}")
    return enc, ext, cfg


def load_image(path, size):
    """size>0 -> square resize to size; size==0 -> keep NATIVE resolution (aspect preserved, rounded to /8).
    The model is fully-convolutional, so it runs at any resolution -- use size=0 or 512 to avoid the 128px
    downscale that makes outputs look soft."""
    img = Image.open(path).convert("RGB")
    if size and size > 0:
        img = img.resize((size, size), Image.LANCZOS)
    else:
        W, H = img.size; rnd = lambda v: max(64, (v // 8) * 8)
        img = img.resize((rnd(W), rnd(H)), Image.LANCZOS)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)


# ------------------------------------------------------------------ analyze one image
@torch.no_grad()
def analyze(enc, ext, cfg, x, seed=1234, id_hex=None):
    if id_hex is not None:                                                          # explicit, deterministic id
        v = int(id_hex, 16); L = cfg.msg_bits
        m = torch.tensor([[(v >> (L - 1 - i)) & 1 for i in range(L)]], dtype=torch.float32, device=DEVICE)
    else:
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        m = (torch.rand(1, cfg.msg_bits, generator=g, device=DEVICE) > 0.5).float()  # seeded random message
    wm = enc(x, m)
    pred = (torch.sigmoid(ext(wm)) > 0.5).float()
    acc = (pred == m).float().mean().item()
    return {"wm": wm, "m": m,
            "psnr": psnr(wm, x), "ssim": ssim(wm, x),
            "maxres": (wm - x).abs().max().item() * 255.0,
            "bitacc": acc}


@torch.no_grad()
def robustness(enc, ext, cfg, x, m, draws=5):
    aug = Augment(getattr(cfg, "crop_scale", (0.25, 1.0)), getattr(cfg, "crop_ratio", (0.75, 1.333))).to(DEVICE)
    wm = enc(x, m)
    rows = {}
    for op in Augment.OPS:
        accs = []
        for _ in range(1 if op == "identity" else draws):
            pred = (torch.sigmoid(ext(aug.apply(wm, op))) > 0.5).float()
            accs.append((pred == m).float().mean().item())
        rows[op] = float(np.mean(accs))
    return rows


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/helix_learned/best.pt")
    ap.add_argument("--images", nargs="+", required=True, help="image paths or globs")
    ap.add_argument("--out", default="learned_infer.png")
    ap.add_argument("--amp", type=float, default=20.0, help="residual amplification for display")
    ap.add_argument("--size", type=int, default=None,
                    help="processing resolution: default = model's img_size (128); 0 = native; e.g. 512")
    ap.add_argument("--robust", action="store_true", help="also report per-transform bit-acc")
    ap.add_argument("--id", default=None, help="embed this hex id (e.g. 0xC0FFEE) instead of a seeded-random one")
    ap.add_argument("--save", action="store_true", help="save each watermarked image as <name>_wm.png")
    args = ap.parse_args()

    paths = [p for pat in args.images for p in (glob.glob(pat) or [pat])]
    enc, ext, cfg = load_model(args.ckpt)
    size = cfg.img_size if args.size is None else args.size
    print(f"[resolution] processing at {'NATIVE' if size == 0 else f'{size}x{size}'}  "
          f"(SSIM below measures ONLY the watermark at this resolution)")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(paths), 3, figsize=(9, 3 * len(paths)))
    if len(paths) == 1: axes = axes[None, :]

    for i, p in enumerate(paths):
        x = load_image(p, size)
        r = analyze(enc, ext, cfg, x, id_hex=args.id)
        wm = r["wm"]
        if args.save:
            out_wm = p.rsplit(".", 1)[0] + "_wm.png"
            Image.fromarray((wm[0].permute(1, 2, 0).cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)).save(out_wm)
            print(f"  saved watermarked -> {out_wm}")
        res = (wm - x)[0].abs().mean(0).cpu().clamp(0, 1)
        print(f"\n{p}")
        print(f"  PSNR={r['psnr']:.1f} dB   SSIM={r['ssim']:.4f}   max-residual={r['maxres']:.1f}/255   "
              f"clean bit-acc={r['bitacc']:.3f}")
        if args.robust:
            rows = robustness(enc, ext, cfg, x, r["m"])
            print("  per-op: " + "  ".join(f"{k}:{v:.3f}" for k, v in rows.items()))
        axes[i, 0].imshow(x[0].permute(1, 2, 0).cpu()); axes[i, 0].set_title(f"cover\n{p.split('/')[-1]}", fontsize=8)
        axes[i, 1].imshow(wm[0].permute(1, 2, 0).cpu().clamp(0, 1))
        axes[i, 1].set_title(f"watermarked  PSNR {r['psnr']:.1f} / SSIM {r['ssim']:.3f}", fontsize=8)
        axes[i, 2].imshow((res * args.amp).clamp(0, 1), cmap="magma")
        axes[i, 2].set_title(f"|residual|x{args.amp:.0f}  max {r['maxres']:.1f}/255", fontsize=8)
        for j in range(3): axes[i, j].axis("off")

    plt.tight_layout(); plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
