#!/usr/bin/env python3
"""
assemble_comparison.py -- Build the multi-scene paper figure once you have images.

Layout (one row per scene):
   [ HELIX plain render ] [ HELIX render (ours) ] [ OpenAI + SynthID ]   + per-row PSNR(plain,helix)

Folders expected (match by scene name, e.g. cat_plain.png / cat_helix.png / cat.png):
   --ours    ours/         (from `python helix_mlx_flux.py --batch`):  <scene>_plain.png, <scene>_helix.png
   --openai  openai/        OpenAI generations carrying SynthID:        <scene>.png
Optional:
   --orig    originals/     real reference photos:                      <scene>.png

Run a self-test with synthetic tiles:  python3 assemble_comparison.py --selftest
Real run: python3 assemble_comparison.py --ours ours --openai openai [--orig originals]
"""
import os, sys, argparse
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def psnr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize(a.shape[1::-1]), float)
    return 10*np.log10(255.0**2 / (np.mean((a-b)**2) + 1e-9))

def load(p):
    return np.asarray(Image.open(p).convert("RGB"))

def scenes_in(folder, suffix):
    out = {}
    if not os.path.isdir(folder): return out
    for f in sorted(os.listdir(folder)):
        if f.endswith(suffix):
            out[f[:-len(suffix)]] = os.path.join(folder, f)
    return out

def build(ours, openai, orig, out="paper_examples"):
    helix = scenes_in(ours, "_helix.png")
    plain = scenes_in(ours, "_plain.png")
    syn   = scenes_in(openai, ".png")
    names = [n for n in helix if n in syn] or list(helix) or list(syn)
    if not names:
        print("No matching scenes found."); return
    cols = ["Plain render (wm OFF)", "HELIX (ours)", "OpenAI + SynthID"]
    nrow = len(names)
    fig, axes = plt.subplots(nrow, 3, figsize=(11, 3.7*nrow + 0.4), squeeze=False)
    for r, name in enumerate(names):
        imgs = [plain.get(name), helix.get(name), syn.get(name)]
        p = psnr(load(plain[name]), load(helix[name])) if (name in plain and name in helix) else None
        for c in range(3):
            ax = axes[r][c]; ax.axis("off")
            if imgs[c]: ax.imshow(load(imgs[c]))
            else: ax.text(0.5, 0.5, "(missing)", ha="center", va="center")
            if r == 0: ax.set_title(cols[c], fontsize=12, fontweight="bold")
        lab = name + (f"\nPSNR off/on\n{p:.1f} dB" if p else "")
        axes[r][0].text(-0.08, 0.5, lab, transform=axes[r][0].transAxes,
                        ha="right", va="center", fontsize=10, fontweight="bold")
    fig.suptitle("HELIX vs SynthID across scenes (cols 1-2: same model, watermark off/on — "
                 "equal quality, different samples)", fontsize=12, y=0.997)
    fig.tight_layout(rect=[0.04, 0, 1, 0.985])
    fig.savefig(out + ".png", dpi=140); fig.savefig(out + ".pdf")
    print(f"Saved {out}.png and {out}.pdf  ({nrow} scenes)")

def selftest():
    """Generate synthetic tiles to verify the layout end-to-end (no models needed)."""
    os.makedirs("ours", exist_ok=True); os.makedirs("openai", exist_ok=True)
    rng = np.random.default_rng(0)
    for i, name in enumerate(["cat", "building", "portrait"]):
        base = np.zeros((256, 256, 3), np.uint8)
        base[..., i % 3] = 120 + (rng.standard_normal((256, 256))*8).astype(np.uint8)
        Image.fromarray(base).save(f"ours/{name}_plain.png")
        wm = np.clip(base + rng.integers(-2, 3, base.shape), 0, 255).astype(np.uint8)
        Image.fromarray(wm).save(f"ours/{name}_helix.png")
        oa = np.clip(base + rng.integers(-6, 7, base.shape), 0, 255).astype(np.uint8)
        Image.fromarray(oa).save(f"openai/{name}.png")
    build("ours", "openai", None, out="paper_examples_selftest")

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="ours")
    ap.add_argument("--openai", default="openai")
    ap.add_argument("--orig", default=None)
    ap.add_argument("--out", default="paper_examples")
    a = ap.parse_args()
    build(a.ours, a.openai, a.orig, a.out)
