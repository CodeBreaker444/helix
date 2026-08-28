# HELIX — an open learned watermark for AI-generated images

HELIX is an **open, self-hostable** learned image watermark of the HiDDeN/MBRS family. An encoder embeds a
**multi-bit identifier** — enough to attribute *which* provider or model produced an image, not merely that
it is AI-generated — as a small, hard-capped pixel residual (±8/255), and a fast convolutional extractor
recovers it in a **single forward pass** (~0.13 ms/image). Because the weights are released, **any** party
can both embed and verify — unlike Google's SynthID, whose detector is closed.

The paper is [`paper/helix_paper_a.pdf`](paper/helix_paper_a.pdf):
*HELIX: Open Learned Watermarking for AI-Generated Images with Multi-Bit Attribution.*

![HELIX watermark on three scenes](assets/comparison.png)

> **Honest scope (read this first).**
> - HELIX is a **pixel-space** watermark. Like every pixel-domain mark it is **removed by full generative
>   re-synthesis (regeneration)** — we make no claim against it, and evaluate only the value-preserving
>   photometric/geometric transforms watermarks are meant to survive.
> - The robustness-tuned mark is **visible** (SSIM ≈ 0.80 at 128², ≈ 0.66 on native 512² images) — the most
>   visible of the three methods we benchmark. That is a deliberate robustness/fidelity trade, stated plainly.
> - Aggressive **real JPEG** (q30) is only *moderate* (≈ 0.60) — better than HiDDeN, well below the
>   JPEG-specialised MBRS. There is no dominant winner; it's a frontier (see below).

---

## What's here

The deployed model is the **lean learned CNN** (`helix_learned_train.py`): a content-independent
encoder/extractor trained through a differentiable augmentation channel. This repo releases the training,
embed, detect, and benchmark scripts, faithful **HiDDeN** and **MBRS** re-implementations for a fair
comparison, and the paper. A separate **research track** (semantic-latent + public-key provenance) is
described [further down](#research-directions--semantic-latent--public-key-provenance).

---

## Install

```bash
git clone https://github.com/codebreaker444/helix.git && cd helix
pip install -r requirements.txt            # numpy scipy matplotlib pillow torch torchvision
```

Training needs a GPU; embedding/detecting on a trained checkpoint runs on CPU in milliseconds.

---

## Quickstart

```bash
# 1. Train (or fine-tune) the watermark. --smoke verifies the full pipeline in seconds first.
python helix_learned_train.py --smoke
python helix_learned_train.py --data /path/to/train_images --val /path/to/val_images \
       --epochs 300 --msg-bits 32 --out runs/helix_final

# 2. Embed a chosen 32-bit identifier into your own images and save the watermarked files.
python helix_learned_infer.py --ckpt runs/helix_final/best.pt \
       --images cat.png building.png --id 0xC0FFEE --size 512 --save

# 3. Detect / attribute — blind, no reference image, just the claimed id.
python helix_learned_detect.py --ckpt runs/helix_final/best.pt --image cat_wm.png --id 0xC0FFEE
#   => watermarked bit-acc 1.00  |  recovered 0xC0FFEE (exact)  |  clean image ≈ 0.50 (chance)
```

Training writes a timestamped log to `runs/<name>/logs/` and evaluates **per-transform bit-accuracy + PSNR +
SSIM + detection latency** every few epochs, printing a GOOD/NOT-YET verdict and saving the best checkpoint.

### Reproduce the three-way benchmark

```bash
python benchmark_watermarks.py --images /path/to/held_out_images \
       --helix-ckpt runs/helix_final/best.pt \
       --hidden-ckpt runs/hidden/best.pt \
       --mbrs-ckpt   runs/mbrs/best.pt --size 128
# prints the table + writes a CSV and a grouped bar chart (assets/benchmark.png)
```

Baselines are trained in the same framework with identical encoder/decoder capacity and matched to ~32 dB by
a PSNR controller, so the **training recipe** is the only variable:

```bash
python baselines.py --method hidden --data ... --val ... --epochs 300 --out runs/hidden
python baselines.py --method mbrs   --data ... --val ... --epochs 300 --out runs/mbrs
```

---

## Results (from the paper)

**Common real-attack benchmark, matched fidelity (~32 dB).** No method dominates — HELIX is the only one with
*no catastrophic axis* (highest worst-case), at the cost of being the most visible:

| Method | SSIM | clean | jpeg30 | blur | crop | **worst-case** |
|---|---|---|---|---|---|---|
| HiDDeN | 0.89 | ~1.0 | **0.52 (cliff)** | high | high | 0.523 |
| MBRS | 0.965 | ~1.0 | **0.92 (champion)** | high | **0.57 (cliff)** | 0.565 |
| **HELIX** | 0.80 | 0.985 | 0.60 | 0.95 | 0.95 | **0.600 (best)** |

**Real JPEG is the honest test.** A differentiable JPEG *proxy* over-reports badly (0.98 on the block-DCT
proxy vs **0.47** on real PIL JPEG). HELIX trains against a **straight-through real JPEG** and reports only
real-JPEG numbers.

**Real-image verification at native 512×512.** A chosen identifier (`0xC0FFEE`) is recovered exactly or
near-exactly (0.97–1.00) while the same images *without* the mark decode at chance (0.50–0.53) — a clean
present/absent test with no reference image. Fidelity on these files: PSNR ≈ 31 dB, SSIM ≈ 0.66.

See [`paper/helix_paper_a.pdf`](paper/helix_paper_a.pdf) for the full protocol, attack parameters, ablations,
and the SynthID comparison.

---

## HELIX vs SynthID (honest positioning)

Contrary to a common belief, SynthID-Image is also **post-hoc and model-independent** (it embeds in a latent
representation, no generator retraining). The real difference is **who can verify**:

| Property | SynthID (Google) | HELIX (ours) |
|---|---|---|
| Embedding | post-hoc, latent-space | post-hoc, pixel-space |
| Needs generator retraining | no | no |
| **Detector / verification** | **closed (issuer-only)** | **open, third-party** |
| Multi-bit id from a real image | (closed) | ✅ `0xC0FFEE`, acc 0.97–1.0 |
| Imperceptibility | **imperceptible** | visible in this config (SSIM 0.66–0.80) |
| Robust to common transforms | yes | yes (blur/JPEG/noise/crop) |
| Survives full regeneration | no | no |

Our advantage is being **open and self-hostable** — not superior imperceptibility.

---

## Repository layout

| File | Purpose | GPU? |
|---|---|---|
| `helix_learned_train.{py,ipynb}` | **Train the HELIX CNN** (encoder+extractor through a differentiable augmentation channel) | train: GPU |
| `helix_learned_infer.py` | Embed a chosen id into your images; report PSNR/SSIM/residual + decode | no |
| `helix_learned_detect.py` | Blind detect / attribute from an image against a claimed id | no |
| `benchmark_watermarks.py` | Three-way real-attack benchmark (HELIX vs HiDDeN vs MBRS) | mixed |
| `baselines.py` | Faithful HiDDeN & MBRS re-implementations, PSNR-matched | train: GPU |
| `paper/helix_paper_a.{tex,pdf}` | **The paper** (learned watermark) + figures | — |

Research-track files (`helix_mlx_flux.py`, `helix_flux_detect.py`, `helix_pubkey_demo.py`, `helix_net.py`,
`helix_inn.py`, …) are listed in the next section.

---

## Research directions — semantic latent + public-key provenance

Alongside the deployed pixel-space model, the repo carries an earlier/parallel research track that embeds the
mark in the **initial sampling latent** of a diffusion model (Flux) and adds cryptographic provenance. It is
**not** the model evaluated in `helix_paper_a`; it is exploratory and documented in its own papers
(`paper/helix_watermark.{tex,pdf}`, `paper/helix_inn_paper.{tex,pdf}`).

- **Semantic-latent carrier** (`helix_mlx_flux.py`, `helix_flux_detect.py`) — a distribution-preserving keyed
  sign pattern in the latent mid-band with a blind, prompt-free decoder (Apple-Silicon / MLX-Flux). Needs
  `pip install -r requirements-mlx.txt` + `huggingface-cli login` (FLUX.1-schnell is gated).
- **Public-key provenance** (`helix_pubkey_demo.py`) — sign `content_hash ‖ id` with an ECDSA key; anyone
  verifies with the public key alone (non-repudiable, unforgeable). No GPU.
- **Content-entanglement / forgery-resistance** — binds the mark to a keyed hash of the image's own content,
  so a single fixed pattern can't be imprinted onto arbitrary images (unlike Tree-Ring / Gaussian Shading).
- **HELIX-Net & INN** (`helix_net.py`, `helix_inn.py`, `helix_consensus.py`) — architectural experiments
  (content-conditioned injection, dual-branch spatial+frequency, invertible network), parked for a later paper.

The same universal limit applies here as everywhere: full re-synthesis removes the mark.

---

## Citation

```bibtex
@misc{chitrada2026helix,
  title  = {HELIX: Open Learned Watermarking for AI-Generated Images with Multi-Bit Attribution},
  author = {Chitrada, Govardhan},
  year   = {2026},
  note   = {ViSNET AI Technology},
  url    = {https://github.com/codebreaker444/helix}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgements / prior art

Builds on the learned-watermarking line — HiDDeN (Zhu et al.), MBRS (Jia et al.), StegaStamp (Tancik et al.),
Stable Signature (Fernandez et al.) — and the removability result of Zhao et al. SynthID (Google DeepMind) is
the motivating closed-system reference. The semantic-latent track builds on Tree-Ring (Wen et al.) and
Gaussian Shading (Yang et al.). See the papers for full references.
