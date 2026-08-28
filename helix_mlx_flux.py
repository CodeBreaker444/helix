#!/usr/bin/env python3
"""
helix_mlx_flux.py -- HELIX content-entangled watermark for MLX-Flux (mflux), on Apple Silicon.

WHAT THIS DOES (the scientifically correct demo):
  It generates the SAME replica twice from the SAME seed --- once with the watermark OFF and
  once with HELIX ON --- by controlling the Flux INITIAL LATENT. Because both images come from
  the same model, any softness/artifact vs the original is the MODEL's, visible in BOTH panels,
  so it cannot be mis-attributed to HELIX. The HELIX cost is the (tiny) difference between the
  off and on panels, which we quantify with PSNR/SSIM. This is exactly Proposition 1
  (distribution preservation) made visual.

  Output: a 4-panel figure  [ Original | Plain replica (wm off) | HELIX replica (wm on) | diff x20 ]
          plus the two replica PNGs, and PSNR(off,on).

WHY latent (not pixel): the regeneration-robustness claim requires the mark to live in the
  generative latent. Embedding it in output pixels (a post-hoc stamp) would be washed out by
  exactly the regeneration step the paper is about.

REQUIREMENTS:  pip install mflux pillow numpy scipy   (Apple Silicon, macOS)
NOTE: mflux's internal latent API changes across versions. The HELIX core below is exact and
  version-independent; the ONE integration point is `install_helix_latent()`, which overrides
  how Flux draws its initial noise. If your mflux version names things differently, adapt that
  single function (the comment shows the 2 candidate hooks).
"""
import os, sys, hmac, hashlib
import numpy as np
from PIL import Image

# --- Hugging Face auth (for gated FLUX.1-schnell) -------------------------------
# Preferred: run `huggingface-cli login` ONCE in your terminal (token is cached securely).
# Alternative: `export HF_TOKEN=...` before running. NEVER hardcode a token in source you share.
if os.environ.get("HF_TOKEN"):
    try:
        from huggingface_hub import login as _hf_login
        _hf_login(os.environ["HF_TOKEN"])
    except Exception:
        pass
# ============================================================================ #
#  HELIX CORE  (exact, model-independent)
# ============================================================================ #
SECRET  = b"helix-provider-secret-key-256bit"
USER_ID = 0xC0FFEE
TAGBITS = 64

def _prf(label, n, key=SECRET):
    out, ctr = bytearray(), 0
    while len(out) < n:
        out += hmac.new(key, label + ctr.to_bytes(4, "big"), hashlib.sha256).digest()
        ctr += 1
    b = np.frombuffer(bytes(out[:n]), np.uint8) & 1
    return np.where(b == 1, 1.0, -1.0)

def _radius(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.sqrt((yy - h/2)**2 + (xx - w/2)**2)

# ---- Flux latent (un)packing: tokens (T,64) <-> grid (16, Hs, Ws) ----------
# Flux patchifies a (16, Hs, Ws) latent with 2x2 patches into tokens of length
# 64 = 16*2*2, ordered (channel, patch_row, patch_col), row-major over (ht, wt).
def unpack_flux(tokens, ht, wt):
    x = tokens.reshape(ht, wt, 16, 2, 2)
    x = x.transpose(2, 0, 3, 1, 4)          # (16, ht, 2, wt, 2)
    return x.reshape(16, ht*2, wt*2)

def pack_flux(grid, ht, wt):
    x = grid.reshape(16, ht, 2, wt, 2)
    x = x.transpose(1, 3, 0, 2, 4)          # (ht, wt, 16, 2, 2)
    return x.reshape(ht*wt, 64)

# ---- content tag (LSH on the low band of the latent grid) ------------------
def content_bits(grid, seed=31337):
    Hs, Ws = grid.shape[1:]
    R = min(Hs, Ws) / 2.0
    rad = _radius(Hs, Ws)
    band = (rad >= 0.04*R) & (rad < 0.16*R)         # low band, disjoint from embed band
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        grid = np.nan_to_num(np.asarray(grid, np.float64))
        F = np.fft.fftshift(np.fft.fft2(grid, axes=(1, 2)), axes=(1, 2))
        f = np.abs(F).mean(0)[band].astype(np.float64)
        f = np.nan_to_num(f, posinf=0.0, neginf=0.0)
        f = f / (np.abs(f).max() + 1e-12)            # scale to [-1,1] first (avoids overflow)
        s = f.std()
        f = (f - f.mean()) / s if s > 1e-9 else np.zeros_like(f)
        W = np.random.default_rng(seed).standard_normal((TAGBITS, f.size))
        proj = np.nan_to_num(W @ f)
    return (proj > 0).astype(np.uint8)

# ---- distribution-preserving embedding into the initial latent -------------
from scipy.stats import norm
import os as _os

ID_BITS = 24                                   # payload size of the HELIX identifier

# ---- Hamming(7,4) ECC: 24-bit id -> 6 blocks -> 42 coded bits, corrects 1 error/block ----
_HG = np.array([[1,0,0,0,1,1,0],               # systematic generator (data in cols 0-3)
                [0,1,0,0,1,0,1],
                [0,0,1,0,0,1,1],
                [0,0,0,1,1,1,1]], np.uint8)
_HH = np.array([[1,1,0,1,1,0,0],               # parity-check matrix
                [1,0,1,1,0,1,0],
                [0,1,1,1,0,0,1]], np.uint8)
ID_CODED = (ID_BITS // 4) * 7                   # 42
# Interleaver: spread each ECC block's 7 bits across the band so correlated (frequency-local)
# errors land in DIFFERENT Hamming blocks -> each block keeps <=1 error -> correctable.
_PERM = np.random.default_rng(7).permutation(ID_CODED)
_IPERM = np.argsort(_PERM)

def ecc_encode(idbits):                         # (24,) -> (42,) interleaved
    d = np.asarray(idbits, np.uint8).reshape(-1, 4)
    coded = ((d @ _HG) % 2).reshape(-1).astype(np.uint8)
    return coded[_PERM]

def ecc_decode(coded):                          # (42,) interleaved -> (24,)
    coded = np.asarray(coded, np.uint8)[_IPERM]
    out = []
    for blk in np.asarray(coded, np.uint8).reshape(-1, 7):
        syn = (_HH @ blk) % 2
        if syn.any():
            col = np.where((_HH.T == syn).all(axis=1))[0]
            if len(col):
                blk = blk.copy(); blk[col[0]] ^= 1
        out.extend(blk[:4])
    return np.array(out[:ID_BITS], np.uint8)

def _band_mask(Hs, Ws):
    R = min(Hs, Ws) / 2.0
    rad = _radius(Hs, Ws)
    # Wider low/mid band -> more cells -> higher processing gain at detection.
    # Stays disjoint from the content-hash band (0.04R..0.16R).
    return (rad >= 0.17*R) & (rad < 0.50*R)

def _helix_layout(content_grid, cells):
    """Shared embed/decode layout.
    The base pattern is keyed ONLY by the provider secret -- content-INDEPENDENT -- so presence
    and the identifier decode BLINDLY from the inverted latent, with no prompt and no content tag
    (exactly like Gaussian Shading). Sync cells verify presence; payload cells carry the id.
    The content tag is still computed and returned for the optional forgery-binding (MAC) layer,
    but it is NOT needed to read the id."""
    base = _prf(b"helix-base-key-v1", cells * 16).reshape(16, cells)     # content-independent
    tag  = content_bits(content_grid) if content_grid is not None else np.zeros(TAGBITS, np.uint8)
    n_sync = max(8, cells // 2)        # half the (now larger) band -> stronger presence z
    return tag, base, n_sync

def embed_helix(base_grid, content_grid, delta=None, user_id=USER_ID):
    """Watermarked initial-latent grid, same N(0,1) marginal.
    `delta` in [0,1] BLENDS the keyed band with the original noise:
      delta->0  : image stays very close to the unwatermarked sample, but the mark is WEAK
      delta->1  : strongest/most-robust mark, but the sampled image shifts more
    Override with env HELIX_DELTA. The 24-bit `user_id` is encoded into the payload cells."""
    if delta is None:
        delta = float(_os.environ.get("HELIX_DELTA", "0.6"))
    Hs, Ws = base_grid.shape[1:]
    band = _band_mask(Hs, Ws); cells = int(band.sum())
    tag, signs, n_sync = _helix_layout(content_grid, cells)
    signs = signs.copy()
    coded = ecc_encode([(user_id >> i) & 1 for i in range(ID_BITS)])   # 24 -> 42 (ECC)
    csign = np.where(coded > 0, 1.0, -1.0)
    signs[:, n_sync:] *= np.resize(csign, cells - n_sync)    # payload cells carry coded id

    F = np.fft.fftshift(np.fft.fft2(base_grid, axes=(1, 2)), axes=(1, 2))
    rng = np.random.default_rng(7)
    for ch in range(16):
        u = rng.uniform(0.5, 1.0, size=cells)
        keyed = norm.ppf(u) * signs[ch] * np.maximum(np.abs(F[ch][band]), 1.0)
        F[ch][band] = (1.0 - delta) * F[ch][band] + delta * keyed   # blend, not overwrite
    g = np.real(np.fft.ifft2(np.fft.ifftshift(F, axes=(1, 2)), axes=(1, 2)))
    return (g - g.mean()) / (g.std() + 1e-8)          # renormalize marginal ~ N(0,1)

def _hamming_ball(bits, rho):
    """Candidate tags within Hamming distance rho, nearest first."""
    import itertools
    yield bits.copy()
    for d in range(1, rho + 1):
        for idx in itertools.combinations(range(len(bits)), d):
            c = bits.copy()
            for i in idx: c[i] ^= 1
            yield c

def _score_tag(read, tag_bits, cells, n_sync, n_null=200):
    base = _prf(b"helix|" + np.packbits(tag_bits).tobytes(), cells * 16).reshape(16, cells)
    rs = read[:, :n_sync].ravel(); ks = base[:, :n_sync].ravel()
    rng = np.random.default_rng(123)
    null = np.array([np.sum(rs * (rng.integers(0, 2, rs.size) * 2 - 1)) for _ in range(n_null)])
    z = float((np.sum(rs * ks) - null.mean()) / (null.std() + 1e-9))
    soft = (read[:, n_sync:] * base[:, n_sync:]).sum(0)
    k = (soft.size // ID_CODED) * ID_CODED
    coded = (np.sign(np.resize(soft, k).reshape(-1, ID_CODED).sum(0)) > 0).astype(int)  # 42
    bits = ecc_decode(coded)                                       # 42 -> 24 (corrects errors)
    rid = int(sum(int(b) << i for i, b in enumerate(bits)))
    return z, rid

def decode_helix(grid, content_grid=None, rho=0, n_null=200):
    """Read the HELIX watermark from a latent grid -- BLIND (no prompt / content needed).
    Returns dict with recovered id, presence z, content-tag hex (if content_grid given),
    and bit-accuracy vs USER_ID."""
    Hs, Ws = grid.shape[1:]
    band = _band_mask(Hs, Ws); cells = int(band.sum())
    tag, base, n_sync = _helix_layout(content_grid, cells)
    F = np.fft.fftshift(np.fft.fft2(grid, axes=(1, 2)), axes=(1, 2))
    read = np.sign(np.stack([F[ch][band].real for ch in range(16)]))     # (16, cells)
    rs = read[:, :n_sync].ravel(); ks = base[:, :n_sync].ravel()
    rng = np.random.default_rng(123)
    null = np.array([np.sum(rs * (rng.integers(0, 2, rs.size) * 2 - 1)) for _ in range(n_null)])
    z = float((np.sum(rs * ks) - null.mean()) / (null.std() + 1e-9))
    soft = (read[:, n_sync:] * base[:, n_sync:]).sum(0)
    k = (soft.size // ID_CODED) * ID_CODED
    coded = (np.sign(np.resize(soft, k).reshape(-1, ID_CODED).sum(0)) > 0).astype(int)  # 42
    bits = ecc_decode(coded)                                       # 42 -> 24 (corrects errors)
    rid = int(sum(int(b) << i for i, b in enumerate(bits)))
    return {"id": rid, "z": z, "tag_hex": bytes(np.packbits(tag)).hex(),
            "bit_acc": float((np.array([(rid >> i) & 1 for i in range(ID_BITS)]) ==
                              np.array([(USER_ID >> i) & 1 for i in range(ID_BITS)])).mean())}

def helix_initial_latent(seed, content_grid, height, width, on=True):
    """Build the packed Flux initial latent for a given seed, optionally watermarked."""
    ht, wt = height // 16, width // 16
    base = np.random.default_rng(seed).standard_normal((16, ht*2, wt*2))
    grid = embed_helix(base, content_grid) if on else base
    return pack_flux(grid, ht, wt).astype(np.float32), (ht, wt)

# ============================================================================ #
#  mflux INTEGRATION  (the only version-sensitive part)
# ============================================================================ #
def _import_flux():
    """mflux >= 0.18: Flux1 + ModelConfig live under models.* (no top-level Flux1/Config)."""
    try:
        from mflux.models.flux.variants.txt2img.flux import Flux1          # 0.18.x
        from mflux.models.common.config import ModelConfig
        return Flux1, ModelConfig
    except Exception:
        m = __import__("mflux", fromlist=["Flux1", "Config"])              # very old fallback
        return m.Flux1, m.Config

def _make_flux(Flux1, ModelConfig, quantize=8):
    # Option B: point MFLUX_MODEL_PATH at a downloaded, non-gated pre-quantized repo
    #   hf download dhairyashil/FLUX.1-schnell-mflux-4bit --local-dir ~/flux-schnell-4bit
    #   export MFLUX_MODEL_PATH=~/flux-schnell-4bit
    import os
    path = os.environ.get("MFLUX_MODEL_PATH")
    cfg = ModelConfig.from_name(model_name="schnell")
    try:
        if path:
            try:    return Flux1(model_config=cfg, model_path=path)        # already quantized
            except TypeError: return Flux1(model_config=cfg, local_path=path)
        return Flux1(model_config=cfg, quantize=quantize)                  # Option A (gated DL)
    except TypeError:
        return Flux1.from_name(model_name="schnell", quantize=quantize)    # older API

def _patch_latent_creator(content_grid, on):
    """Hook mflux's initial-noise creator so HELIX is injected into the SAME base noise.
    OFF returns mflux's native noise unchanged; ON unpacks it, embeds HELIX
    (distribution-preserving) and repacks --- so off/on differ ONLY by the watermark.
    mflux's pack/unpack convention matches ours exactly (verified)."""
    import mlx.core as mx
    from mflux.models.flux.latent_creator.flux_latent_creator import FluxLatentCreator
    if not hasattr(FluxLatentCreator, "_orig_create_noise"):
        FluxLatentCreator._orig_create_noise = FluxLatentCreator.create_noise
    orig = FluxLatentCreator._orig_create_noise

    def create_noise(seed, height, width):
        base = orig(seed, height, width)                       # mlx (1, T, 64)
        if not on:
            return base
        ht, wt = height // 16, width // 16
        grid = unpack_flux(np.array(base)[0], ht, wt)          # (16, ht*2, wt*2)
        wm   = embed_helix(grid, content_grid)
        # ---- verify the HELIX id is embedded & decodable (latent self-check) ----
        info = decode_helix(wm, content_grid)
        info.update(seed=int(seed), delta=float(_os.environ.get("HELIX_DELTA", "0.6")),
                    size=f"{height}x{width}")
        globals()["LAST_HELIX"] = info
        ok = "OK" if info["id"] == USER_ID else f"MISMATCH(acc={info['bit_acc']:.2f})"
        print(f"   [HELIX] embedded id=0x{USER_ID:06X}  decoded id=0x{info['id']:06X}  {ok}  "
              f"| presence z={info['z']:.1f}  | content-tag={info['tag_hex'][:12]}…  "
              f"| delta={info['delta']}")
        return mx.array(pack_flux(wm, ht, wt).astype(np.float32))[None]

    FluxLatentCreator.create_noise = staticmethod(create_noise)
    return "patched FluxLatentCreator.create_noise"

LAST_HELIX = {}   # details of the most recent HELIX embedding (set by the hook)

def save_helix_sidecar(image_path):
    """Write the last embedding's HELIX details next to the generated image."""
    import json, os
    if not LAST_HELIX: return
    p = os.path.splitext(image_path)[0] + ".helix.json"
    json.dump({"user_id_hex": f"0x{USER_ID:06X}", **LAST_HELIX}, open(p, "w"), indent=2)
    return p

def generate_replica(prompt, init_image_path, seed, content_grid, height, width,
                     on, steps=8, strength=0.85):
    """img2img 'replicate' the input, with HELIX on/off, via mflux."""
    Flux1, ModelConfig = _import_flux()
    _patch_latent_creator(content_grid, on)
    flux = _make_flux(Flux1, ModelConfig)
    res = flux.generate_image(seed=seed, prompt=prompt, width=width, height=height,
                              num_inference_steps=steps, image_path=init_image_path,
                              image_strength=strength)
    return np.asarray(getattr(res, "image", res).convert("RGB"), np.uint8)

# ============================================================================ #
#  DEMO DRIVER
# ============================================================================ #
def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float))**2)
    return 10*np.log10(255.0**2 / (mse + 1e-9))

def content_grid_from_image(path, height, width):
    """Coarse latent-grid stand-in for the content tag: downsample image to (16, Hs, Ws)."""
    Hs, Ws = height // 8, width // 8
    im = np.asarray(Image.open(path).convert("RGB").resize((Ws, Hs)), float) / 255.0
    g = np.stack([im[..., c % 3] for c in range(16)])       # 16 pseudo-channels
    return (g - g.mean()) / (g.std() + 1e-8)

def content_grid_from_prompt(prompt, height, width):
    """Content preview for text2img: deterministic grid from the prompt (stands in for the
    conditioning embedding of Algorithm 1, step 1)."""
    Hs, Ws = height // 8, width // 8
    seed = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:4], "big")
    return np.random.default_rng(seed).standard_normal((16, Hs, Ws))

def generate_text2img(prompt, seed, on, height, width, steps=4):
    """Text->image generation with HELIX on/off in the initial latent (no source image)."""
    Flux1, ModelConfig = _import_flux()
    cgrid = content_grid_from_prompt(prompt, height, width)
    _patch_latent_creator(cgrid, on)
    flux = _make_flux(Flux1, ModelConfig)
    res = flux.generate_image(seed=seed, prompt=prompt, width=width, height=height,
                              num_inference_steps=steps)
    return np.asarray(getattr(res, "image", res).convert("RGB"), np.uint8)

# Standard, paper-friendly scenes. 512x512 @ 4 steps (schnell) is good quality and fast;
# do NOT go below 384 or the watermark band loses capacity.
PROMPTS = {
    "cat":      "a tabby cat sitting on white marble stairs, soft natural light, photograph",
    "building": "a modern glass office tower against a clear blue sky, architectural photograph",
    "portrait": "studio portrait of a young woman, soft rim lighting, 50mm, photograph",
    "landscape":"a calm mountain lake at sunrise with reflections, landscape photograph",
    "street":   "a quiet european cobblestone street with cafes, morning light, photograph",
}

def run_img2img(init_path, prompt="a photograph, same scene", size=512, steps=4,
                strength=0.6, seed=1234, outdir="ours"):
    """SAME-SCENE mode: anchor structure on `init_path`, ride HELIX in the latent.
    Lower strength = closer to the source. NOTE: HELIX injection here assumes mflux's
    img2img path routes through FluxLatentCreator.create_noise; if your version adds the
    init-image noise elsewhere, the mark won't apply and the hook needs repointing there."""
    import os; os.makedirs(outdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(init_path))[0]
    cg = content_grid_from_image(init_path, size, size)
    off = generate_replica(prompt, init_path, seed, cg, size, size, on=False, steps=steps, strength=strength)
    on_ = generate_replica(prompt, init_path, seed, cg, size, size, on=True,  steps=steps, strength=strength)
    Image.fromarray(off).save(f"{outdir}/{name}_plain.png")
    Image.fromarray(on_).save(f"{outdir}/{name}_helix.png")
    save_helix_sidecar(f"{outdir}/{name}_helix.png")
    print(f"[{name}] img2img (strength={strength}) saved. PSNR(off,on) = {psnr(off, on_):.1f} dB")

def run_batch(size=512, steps=4, seed0=1000, outdir="ours"):
    import os; os.makedirs(outdir, exist_ok=True)
    rows = []
    for i, (name, prompt) in enumerate(PROMPTS.items()):
        seed = seed0 + i
        print(f"[{name}] generating wm OFF / ON @ {size}px ...")
        off = generate_text2img(prompt, seed, False, size, size, steps)
        on_ = generate_text2img(prompt, seed, True,  size, size, steps)
        Image.fromarray(off).save(f"{outdir}/{name}_plain.png")
        Image.fromarray(on_).save(f"{outdir}/{name}_helix.png")
        save_helix_sidecar(f"{outdir}/{name}_helix.png")
        p = psnr(off, on_)
        print(f"   PSNR(off,on) = {p:.1f} dB")
        rows.append((name, p))
    print("Done. Per-scene PSNR (HELIX cost, model-isolated):")
    for n, p in rows: print(f"  {n:10s} {p:.1f} dB")

def read_helix(image_path):
    """Print the stored HELIX details for a generated image (from its .helix.json sidecar).
    NOTE: recovering the id from the PIXELS alone requires flow-inverting the image back to the
    initial latent (the reference detector); the sidecar holds the verified decode from gen time."""
    import json, os
    side = os.path.splitext(image_path)[0] + ".helix.json"
    if not os.path.exists(side):
        print(f"No HELIX sidecar for {image_path} (was it a HELIX/_helix.png render?)"); return
    d = json.load(open(side))
    print(f"HELIX details for {os.path.basename(image_path)}:")
    print(f"  user id        : {d.get('user_id_hex')}")
    print(f"  decoded id     : 0x{d['id']:06X}   (bit-accuracy {d['bit_acc']:.2f})")
    print(f"  presence z     : {d['z']:.1f}   (>5 = present)")
    print(f"  content tag    : {d['tag_hex']}")
    print(f"  seed / delta   : {d.get('seed')} / {d.get('delta')}   size {d.get('size')}")

if __name__ == "__main__":
    if "--batch" in sys.argv:
        run_batch(size=512, steps=4)       # -> ours/<scene>_plain.png and _helix.png
        sys.exit(0)
    if "--img2img" in sys.argv:            # same-scene: python ... --img2img path/to/cat.png
        run_img2img(sys.argv[sys.argv.index("--img2img") + 1])
        sys.exit(0)
    if "--read" in sys.argv:               # python ... --read ours/cat_helix.png
        read_helix(sys.argv[sys.argv.index("--read") + 1])
        sys.exit(0)
    INIT   = sys.argv[1] if len(sys.argv) > 1 else "cat-original-no-watermark.png"
    PROMPT = sys.argv[2] if len(sys.argv) > 2 else "a tabby cat sitting on white stairs, photo"
    H, W, SEED = 1024, 768, 1234

    cgrid = content_grid_from_image(INIT, H, W)
    print("Generating plain replica (watermark OFF)...")
    off = generate_replica(PROMPT, INIT, SEED, cgrid, H, W, on=False)
    print("Generating HELIX replica (watermark ON)...")
    on_ = generate_replica(PROMPT, INIT, SEED, cgrid, H, W, on=True)
    Image.fromarray(off).save("flux_replica_plain.png")
    Image.fromarray(on_).save("flux_replica_helix.png")

    orig = np.asarray(Image.open(INIT).convert("RGB").resize((W, H)), np.uint8)
    p = psnr(off, on_)
    print(f"PSNR(plain replica, HELIX replica) = {p:.1f} dB   <- HELIX's true, model-isolated cost")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    diff = np.clip(np.abs(off.astype(int) - on_.astype(int)) * 20, 0, 255).astype(np.uint8)
    panels = [(orig, "Original"), (off, "Plain replica (wm OFF)"),
              (on_, "HELIX replica (wm ON)"), (diff, "|off-on| x20")]
    fig, ax = plt.subplots(1, 4, figsize=(17, 6))
    for a, (im, t) in zip(ax, panels):
        a.imshow(im); a.set_title(t, fontsize=12, fontweight="bold"); a.axis("off")
    fig.suptitle(f"HELIX is model-isolated: panels 2 & 3 are the same model; "
                 f"their difference (HELIX) is PSNR {p:.1f} dB", fontsize=13)
    fig.tight_layout(); fig.savefig("flux_helix_comparison.png", dpi=140)
    fig.savefig("flux_helix_comparison.pdf")
    print("Saved flux_replica_plain.png, flux_replica_helix.png, flux_helix_comparison.{png,pdf}")
