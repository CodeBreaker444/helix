#!/usr/bin/env python3
"""
helix_flux_detect.py -- Read the HELIX id from a generated IMAGE FILE (no sidecar),
by flow-inverting the Flux generation back to the initial latent, then decoding.

Pipeline (mirrors mflux 0.18 generation in reverse):
  image -> VAE.encode -> pack            (the data-side latent z0, sigma=0)
        -> reverse rectified-flow Euler  (latents -= v(latents,t)*(sigma[t+1]-sigma[t]),
                                          velocity from the Flux transformer, NULL prompt)
        -> unpack -> read HELIX band -> decode id + presence z   (Hamming-ball over content tag)

Forward step in mflux LinearScheduler:  latents += v * (sigma[t+1] - sigma[t])      (Euler)
So inversion runs the steps in reverse and SUBTRACTS. This is the standard explicit-Euler
flow inversion; for 4-step schnell it is approximate. Knobs if recovery is weak:
  --steps N        : MUST match the steps used at generation (schnell: 4)
  --prompt "..."   : use the original prompt instead of the null prompt (sharper inversion)
  --rho R          : content-tag Hamming search radius (default 2)

Usage:  python helix_flux_detect.py ours/cat_helix.png            (schnell, 4 steps, null prompt)
        python helix_flux_detect.py img.png --steps 4 --prompt "a tabby cat" --rho 2

REQUIRES the same env as generation (mflux 0.18, Apple Silicon, model access). Cannot run off-device.
"""
import sys, argparse
import numpy as np

import helix_mlx_flux as H   # HELIX core: content_grid_from_image, decode_helix, model loaders


def _load_model():
    Flux1, ModelConfig = H._import_flux()
    return H._make_flux(Flux1, ModelConfig)


def _null_prompt_embeds(flux, prompt=""):
    # mflux's CLIP tokenizer returns zero tokens for an empty string (argmax then fails),
    # so a true null prompt isn't possible; use a neutral minimal prompt instead.
    prompt = prompt or "a photo"
    from mflux.models.flux.model.flux_text_encoder.prompt_encoder import PromptEncoder
    return PromptEncoder.encode_prompt(
        prompt=prompt,
        prompt_cache=flux.prompt_cache,
        t5_tokenizer=flux.tokenizers["t5"],
        clip_tokenizer=flux.tokenizers["clip"],
        t5_text_encoder=flux.t5_text_encoder,
        clip_text_encoder=flux.clip_text_encoder,
    )


def invert_to_initial_latent(flux, image_path, height, width, steps, prompt="", refine=4):
    """Flow-invert a generated image back to its initial latent grid (16,Hs,Ws).
    FIXED-POINT (implicit-Euler) inversion: the forward step is x_next = x + v(x,t)*dt, so the
    exact pre-image satisfies x = x_next - v(x,t)*dt, solved by `refine` fixed-point iterations
    (near-exact, unlike a single explicit-Euler step)."""
    import mlx.core as mx
    from mflux.models.common.config.config import Config
    from mflux.models.common.latent_creator.latent_creator import LatentCreator
    from mflux.models.flux.latent_creator.flux_latent_creator import FluxLatentCreator

    # 1. image -> clean (sigma=0) packed latent
    encoded = LatentCreator.encode_image(
        vae=flux.vae, image_path=image_path, height=height, width=width,
        tiling_config=getattr(flux, "tiling_config", None),
    )
    latents = FluxLatentCreator.pack_latents(encoded, height, width)     # (1, T, 64)

    # 2. config + prompt + sigma schedule (guidance=0 for schnell)
    config = Config(model_config=flux.model_config, num_inference_steps=steps,
                    height=height, width=width, guidance=0.0, scheduler="linear")
    pe, ppe = _null_prompt_embeds(flux, prompt)
    sigmas = config.scheduler.sigmas                                     # len steps+1

    def velocity(x, t):
        xs = config.scheduler.scale_model_input(x, t)
        return flux.transformer(t=t, config=config, hidden_states=xs,
                                prompt_embeds=pe, pooled_prompt_embeds=ppe).astype(x.dtype)

    # 3. reverse the trajectory; each step solved by fixed-point iteration (with early stop)
    for t in reversed(range(steps)):
        dt = (sigmas[t + 1] - sigmas[t]).astype(latents.dtype)
        x_next = latents
        x = x_next                                  # initial guess
        for _ in range(max(1, refine)):
            x_new = x_next - velocity(x, t) * dt    # x_t = x_{t+1} - v(x_t,t)*dt
            mx.eval(x_new)
            delta_x = float(mx.mean(mx.abs(x_new - x)))
            x = x_new
            if delta_x < 1e-3:                       # converged -> stop early (saves evals)
                break
        latents = x

    # 4. unpack to the 16-channel grid the HELIX band lives in
    x = FluxLatentCreator.unpack_latents(latents=latents, height=height, width=width)  # (1,16,Hs,Ws)
    return np.array(x)[0]


def detect(image_path, steps=4, prompt="", rho=2, refine=4):
    from PIL import Image
    W, H_ = Image.open(image_path).size                 # PIL: (width, height)
    width = 16 * (W // 16); height = 16 * (H_ // 16)
    print(f"Inverting {image_path} @ {width}x{height}, {steps} steps, refine={refine}, "
          f"prompt='{prompt or 'a photo (neutral default)'}' ...")
    flux = _load_model()
    grid = invert_to_initial_latent(flux, image_path, height, width, steps, prompt, refine=refine)
    cgrid = H.content_grid_from_image(image_path, height, width)
    info = H.decode_helix(grid, cgrid, rho=rho)
    present = info["z"] > 5.0
    print("\n=== HELIX detection ===")
    print(f"  watermark present : {'YES' if present else 'no'}   (presence z = {info['z']:.1f})")
    if present:
        print(f"  decoded id        : 0x{info['id']:06X}")
        print(f"  content tag       : {info['tag_hex'][:16]}")
        print(f"  bit-acc vs USER_ID: {info['bit_acc']:.2f}  (1.0 => exact match to 0x{H.USER_ID:06X})")
    else:
        print("  (no HELIX signature recovered; if you expected one, try matching --steps to the")
        print("   generation, passing the original --prompt, or raising --rho.)")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--rho", type=int, default=2)
    ap.add_argument("--refine", type=int, default=4, help="fixed-point inversion iterations/step")
    a = ap.parse_args()
    detect(a.image, steps=a.steps, prompt=a.prompt, rho=a.rho, refine=a.refine)
