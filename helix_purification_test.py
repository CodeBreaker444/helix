#!/usr/bin/env python3
"""
helix_purification_test.py -- Does HELIX survive SAME-MODEL purification (regime (a))?

This is the test that actually probes the paper's "better than SynthID" claim. It does NOT
re-synthesize with a different model (that removes every watermark, incl. SynthID -- regime (b),
your OpenAI test). Instead it applies the mild, image-preserving operations that pixel-domain
marks like SynthID are known to die to, and checks whether HELIX still detects:

  Test 0  baseline           : detect on the original HELIX image (sanity)
  Test 1  VAE round-trip     : encode -> decode through Flux's own autoencoder, then detect
                               (the autoencoder bottleneck at the heart of "regeneration")
  Test 2  low-strength img2img: re-run Flux img2img on the HELIX image, watermark OFF, at
                               strength 0.25 and 0.40 (diffusion purification), then detect

Interpretation:
  * If HELIX survives 1 & 2 (z>5)  -> the regime-(a) advantage over pixel marks is real;
                                      scope the paper to "purification/degradation".
  * If it dies even here           -> drop the regeneration claim; lean on forgery-resistance.

Usage:  python helix_purification_test.py ours/cat_plain_helix.png
Requires the same env as generation (mflux 0.18, Apple Silicon, model access).
"""
import sys
import numpy as np
from PIL import Image

import helix_mlx_flux as H       # decode_helix (blind), model loaders
import helix_flux_detect as D    # invert_to_initial_latent, _load_model


def _dims(path):
    w, h = Image.open(path).size
    return 16 * (w // 16), 16 * (h // 16)          # (width, height), multiples of 16


def detect_blind(flux, path, refine=4, steps=4):
    """Flow-invert the image and read the (content-independent) HELIX core. Blind, no prompt."""
    width, height = _dims(path)
    grid = D.invert_to_initial_latent(flux, path, height, width, steps, "", refine=refine)
    info = H.decode_helix(grid)                     # content-independent core -> blind
    info["present"] = info["z"] > 5.0
    info["exact"] = (info["id"] == H.USER_ID)
    return info


# ---------------------------------------------------------------- Test 1: VAE round-trip
def vae_roundtrip(flux, path, out_path):
    from mflux.utils.image_util import ImageUtil
    from mflux.models.common.vae.vae_util import VAEUtil
    width, height = _dims(path)
    tiling = getattr(flux, "tiling_config", None)
    img = ImageUtil.scale_to_dimensions(ImageUtil.load_image(path), width, height)
    arr = ImageUtil.to_array(img)                                  # (1,3,H,W) in [-1,1]
    enc = VAEUtil.encode(vae=flux.vae, image=arr, tiling_config=tiling)   # (1,16,H/8,W/8)
    dec = VAEUtil.decode(vae=flux.vae, latent=enc, tiling_config=tiling)  # (1,3,H,W)
    pil = ImageUtil._numpy_to_pil(ImageUtil._to_numpy(ImageUtil._denormalize(dec)))
    pil.save(out_path)
    return out_path


# ---------------------------------------------------------- Test 2: low-strength img2img
def img2img_purify(flux, path, strength, out_path, seed=0, steps=4):
    width, height = _dims(path)
    # watermark OFF: plain img2img purification with the same model (no HELIX embedding here)
    res = flux.generate_image(seed=seed, prompt="a photo", width=width, height=height,
                              num_inference_steps=steps, image_path=path, image_strength=strength)
    pil = getattr(res, "image", res)
    pil.save(out_path)
    return out_path


def _row(name, info):
    verdict = "SURVIVES" if info["present"] and info["exact"] else \
              ("present-only" if info["present"] else "REMOVED")
    print(f"  {name:24s} z={info['z']:6.1f}  id=0x{info['id']:06X}  "
          f"bit_acc={info['bit_acc']:.2f}  -> {verdict}")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "ours/cat_plain_helix.png"
    print(f"Loading model and testing same-model purification on {src} ...\n")
    flux = D._load_model()

    print("== Test 0: baseline (no attack) ==")
    _row("original HELIX image", detect_blind(flux, src))

    print("\n== Test 1: VAE round-trip (encode->decode) ==")
    rt = vae_roundtrip(flux, src, "_purify_vae_roundtrip.png")
    _row("VAE round-trip", detect_blind(flux, rt))

    print("\n== Test 2: low-strength img2img (diffusion purification, wm OFF) ==")
    for s in (0.25, 0.40):
        out = f"_purify_img2img_s{int(s*100)}.png"
        img2img_purify(flux, src, s, out)
        _row(f"img2img strength={s}", detect_blind(flux, out))

    print("\nKey: SURVIVES = present (z>5) AND exact id; present-only = detected but id off; "
          "REMOVED = z<=5.\nThese are regime-(a) (same-model) attacks. Full re-synthesis by a "
          "DIFFERENT model (your OpenAI test) removes every watermark, incl. SynthID.")
