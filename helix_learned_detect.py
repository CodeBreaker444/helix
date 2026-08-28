"""Detect / decode the watermark from an ALREADY-watermarked (or attacked) image.

    python helix_learned_detect.py --ckpt runs/helix_learned_final/best.pt --image cat_watermarked.png
    python helix_learned_detect.py --ckpt ... --image cat_wm_jpeg.png --seed 1234   # +bit-accuracy vs known id

Decodes at the image's native resolution (the extractor is resolution-agnostic). No re-embedding.
"""
import argparse, numpy as np, torch
from dataclasses import fields
from PIL import Image
from helix_learned_train import Config, Extractor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/helix_learned_final/best.pt")
ap.add_argument("--image", required=True)
ap.add_argument("--size", type=int, default=0, help="0 = native; else square-resize to this")
ap.add_argument("--id", default=None, help="claimed id in hex (e.g. 0xC0FFEE) -> prints exact bit-accuracy")
ap.add_argument("--seed", type=int, default=None, help="alt: if id was a seeded-random message, its seed")
args = ap.parse_args()

def id_to_bits(hx, L):
    v = int(hx, 16)
    return torch.tensor([(v >> (L - 1 - i)) & 1 for i in range(L)], device=DEVICE)

# ---- load only the extractor, arch rebuilt from the checkpoint's own cfg ----
ck = torch.load(args.ckpt, map_location=DEVICE)
cfg = Config(**{k: v for k, v in ck["cfg"].items() if k in {f.name for f in fields(Config)}})
ext = Extractor(cfg).to(DEVICE); ext.load_state_dict(ck["ext"]); ext.eval()

# ---- load the (already-watermarked / attacked) image ----
img = Image.open(args.image).convert("RGB")
if args.size > 0:
    img = img.resize((args.size, args.size), Image.LANCZOS)
x = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

# ---- decode ----
with torch.no_grad():
    prob = torch.sigmoid(ext(x)[0])                       # (msg_bits,) per-bit probability
bits = (prob > 0.5).int()
confidence = (2 * (prob - 0.5).abs().mean()).item()       # 0..1; near 1 = confident (likely watermarked)
hex_id = hex(int("".join(map(str, bits.tolist())), 2))

print(f"image size processed : {tuple(x.shape[2:])}")
print(f"recovered {cfg.msg_bits} bits : {bits.tolist()}")
print(f"recovered id (hex)   : {hex_id}")
print(f"decode confidence    : {confidence:.3f}   (clean/unmarked images sit near 0)")

# ---- exact bit-accuracy against a KNOWN payload (definitive present/absent test) ----
m = None
if args.id is not None:
    m = id_to_bits(args.id, cfg.msg_bits)
elif args.seed is not None:
    g = torch.Generator(device=DEVICE).manual_seed(args.seed)
    m = (torch.rand(1, cfg.msg_bits, generator=g, device=DEVICE) > 0.5).int()[0]
if m is not None:
    acc = (bits == m).float().mean().item()
    src = f"id {args.id}" if args.id is not None else f"seed {args.seed}"
    print(f"bit-accuracy vs known {src}: {acc:.3f}   "
          f"({'PRESENT' if acc > 0.9 else 'absent / heavily degraded'})")
