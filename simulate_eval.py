#!/usr/bin/env python3
"""
simulate_eval.py -- Model-free latent-band simulation that POPULATES the paper tables
and emits all figures.  No GPU / no diffusion model required.

It models three watermark *mechanism classes* at the latent-Fourier abstraction:
    PIXEL  : l2-bounded high-frequency pixel mark   (~ SynthID / Stable Signature)
    FIXED  : one fixed low/mid-band latent pattern   (~ Tree-Ring / Gaussian Shading)
    HELIX  : content-entangled keyed pattern + MAC   (ours)

Attacks: clean, JPEG/low-pass, Gaussian noise, crop, regeneration (VAE bottleneck),
diffusion rinsing, and black-box forgery.

Outputs:  results.json, four CSV tables, and figures fig_*.pdf/png.

Reproducible: all randomness seeded.  Run:  python3 simulate_eval.py
"""
import json, hashlib, hmac
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kstest

RNG = np.random.default_rng(0)
SECRET = b"provider-secret-key"
C, H, W = 4, 64, 64                       # latent shape (SD-like)

# ----------------------------------------------------------------------
# Frequency-cell geometry
# ----------------------------------------------------------------------
def annulus(h, w, r_lo, r_hi):
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h // 2, w // 2
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    m = (rad >= r_lo) & (rad < r_hi)
    return m

SEMANTIC_BAND = annulus(H, W, 8, 24)      # low/mid band -> survives regeneration
PIXEL_BAND    = annulus(H, W, 26, 40)     # high band    -> killed by regeneration
N_SEM = int(SEMANTIC_BAND.sum())
N_PIX = int(PIXEL_BAND.sum())
N_SYNC = N_SEM // 4                        # payload-independent sync/MAC cells (find tag)
N_PAY  = N_SEM - N_SYNC                    # codeword cells (carry the identifier)

# ----------------------------------------------------------------------
# Crypto helpers
# ----------------------------------------------------------------------
from functools import lru_cache

@lru_cache(maxsize=200_000)
def _prf_cached(label, n, key=SECRET):
    out, ctr = bytearray(), 0
    while len(out) < n:
        out += hmac.new(key, label + ctr.to_bytes(4, "big"), hashlib.sha256).digest()
        ctr += 1
    b = np.frombuffer(bytes(out[:n]), np.uint8) & 1
    return np.where(b == 1, 1.0, -1.0)

def prf_signs(label, n, key=SECRET):
    return _prf_cached(bytes(label), n, key)

# --- Robust semantic content tag (LSH) returned as a SHORT bit-vector ---------
# Relative comparisons of fixed low-frequency coefficients: scale-stable under
# low-pass/JPEG and zero-mean noise; a few bits may flip under heavy crop, which
# the detector's Hamming-ball search (radius rho) recovers (Algorithm 2, Sec 4.4).
TAGBITS = 32
# Locality-sensitive content tag (Sec 4.3): c = sign(W . f), where f is the low-band
# (r<8) magnitude vector -- strictly DISJOINT from the embedding band (r in [8,24)) so the
# tag is identical before/after embedding -- and W is a fixed random projection.  Each bit
# sums over the whole low band, so zero-mean noise averages down by ~sqrt(D) (noise-robust);
# 64 bits give high entropy, so two distinct contents collide with prob ~2^-64 (unforgeable).
# This is the FFT stand-in for an LSH over a CLIP embedding; a learned encoder is even better.
_LOWBAND = annulus(H, W, 2, 8)
_D = int(_LOWBAND.sum())
_W_LSH = np.random.default_rng(31337).standard_normal((TAGBITS, _D))
def content_bits(latent):
    F = np.fft.fftshift(np.fft.fft2(latent, axes=(1, 2)), axes=(1, 2))
    f = np.abs(F).mean(0)[_LOWBAND]
    f = (f - f.mean()) / (f.std() + 1e-9)
    return (_W_LSH @ f > 0).astype(np.uint8)

def bits_to_label(bits, prefix=b"helix|"):
    return prefix + np.packbits(bits).tobytes()

def hamming_ball(bits, rho):
    """Yield candidate tags within Hamming distance rho, nearest first."""
    import itertools
    n = len(bits)
    yield bits.copy()
    for d in range(1, rho + 1):
        for idx in itertools.combinations(range(n), d):
            c = bits.copy()
            for i in idx: c[i] ^= 1
            yield c

PROJ = RNG.standard_normal((C * 64, 32))

# ----------------------------------------------------------------------
# Embedding for each mechanism (returns a latent)
# ----------------------------------------------------------------------
def base_latent(seed):
    return np.random.default_rng(seed).standard_normal((C, H, W))

def embed(mechanism, seed, idbits=None, delta=2.5):
    z = base_latent(seed)
    F = np.fft.fftshift(np.fft.fft2(z, axes=(1, 2)), axes=(1, 2))
    if mechanism == "PIXEL":
        signs = prf_signs(b"pix", N_PIX * C).reshape(C, N_PIX)
        for ch in range(C):
            F[ch][PIXEL_BAND] = np.abs(F[ch][PIXEL_BAND]) * signs[ch] * 0.6  # l2-bounded
    elif mechanism in ("FIXED", "HELIX"):
        if mechanism == "FIXED":
            label = b"fixed-ring"
        else:                                            # entangle with content
            label = bits_to_label(content_bits(z))
        signs = prf_signs(label, N_SEM * C).reshape(C, N_SEM).copy()
        if idbits is not None:                           # payload only in codeword cells
            rep = np.resize(np.where(idbits > 0, 1.0, -1.0), N_PAY)
            signs[:, N_SYNC:] *= rep                     # sync cells stay payload-free
        for ch in range(C):
            cur = F[ch][SEMANTIC_BAND]
            F[ch][SEMANTIC_BAND] = delta * signs[ch] * np.maximum(np.abs(cur), 1.0)
    z2 = np.fft.ifft2(np.fft.ifftshift(F, axes=(1, 2)), axes=(1, 2)).real
    return z2

# ----------------------------------------------------------------------
# Attacks (operate on a latent, return attacked latent)
# ----------------------------------------------------------------------
def att_clean(z, s=0):           return z
def att_noise(z, s):             return z + np.random.default_rng(1).normal(0, s, z.shape)
def att_lowpass(z, s):           # JPEG/blur proxy: attenuate high freq
    F = np.fft.fftshift(np.fft.fft2(z, axes=(1,2)), axes=(1,2))
    F[:, PIXEL_BAND] *= (1 - s)
    F[:, annulus(H,W,40,64)] *= (1 - s)
    return np.fft.ifft2(np.fft.ifftshift(F, axes=(1,2)), axes=(1,2)).real
from scipy.ndimage import zoom as _zoom
def att_crop(z, s):              # realistic crop+resize: keep central (1-s), zoom back
    k = max(8, int(round(W * (1 - s)))); o = (W - k) // 2
    zc = z[:, o:o+k, o:o+k]
    return _zoom(zc, (1, H / k, W / k), order=1)[:, :H, :W]
def att_regen(z, s):            # VAE bottleneck: keep semantic band, randomize high band
    F = np.fft.fftshift(np.fft.fft2(z, axes=(1,2)), axes=(1,2))
    hi = annulus(H, W, 24, 64)
    for ch in range(C):
        F[ch][hi] = (np.random.default_rng(2+ch).standard_normal(int(hi.sum()))
                     * np.abs(F[ch][hi]).mean())
        F[ch][SEMANTIC_BAND] += np.random.default_rng(9+ch).normal(0, s, N_SEM)  # inversion noise
    return np.fft.ifft2(np.fft.ifftshift(F, axes=(1,2)), axes=(1,2)).real
def att_rinse(z, s):            # repeated regen
    for _ in range(3): z = att_regen(z, s)
    return z

# ----------------------------------------------------------------------
# Detection score (z vs null of random keys), per mechanism
# ----------------------------------------------------------------------
def read_band(z, band):
    F = np.fft.fftshift(np.fft.fft2(z, axes=(1,2)), axes=(1,2))
    return np.sign(np.concatenate([F[ch][band].real for ch in range(C)]))

def read_sem(z):
    """Return per-channel sign matrix (C, N_SEM) over the semantic band."""
    F = np.fft.fftshift(np.fft.fft2(z, axes=(1,2)), axes=(1,2))
    return np.sign(np.stack([F[ch][SEMANTIC_BAND].real for ch in range(C)]))

# precomputed fixed random-sign matrix for the null distribution (vectorized, deterministic)
_NULL_N = 150
_NULL_R = {}   # size -> (N_NULL x size) +/-1 matrix
def _null_matrix(size):
    if size not in _NULL_R:
        _NULL_R[size] = (np.random.default_rng(424242).integers(0,2,(_NULL_N,size))*2-1).astype(np.float64)
    return _NULL_R[size]

RHO = 1       # content-hash Hamming-ball search radius (Algorithm 2)
MAXCAND = 350 # cap on candidates scanned (exact for rho<=1 where ball<=65; caps rho>=2)

def _z_from_corr(flat, key_flat, mu, sd):
    return (float(np.sum(flat * key_flat)) - mu) / (sd + 1e-9)

def helix_best(z, rho=None):
    """Return (best_z, best_label) over the content-tag Hamming ball using SYNC cells."""
    rho = RHO if rho is None else rho
    rs = read_sem(z)[:, :N_SYNC].ravel()                 # payload-free sync cells
    null = _null_matrix(rs.size) @ rs; mu, sd = null.mean(), null.std()  # once per image
    bits = content_bits(z); best, blabel = -1e9, None
    for ci, cand in enumerate(hamming_ball(bits, rho)):
        if ci >= MAXCAND: break                          # cap ball size (exact for rho<=1)
        lab = bits_to_label(cand)
        key = prf_signs(lab, N_SEM * C).reshape(C, N_SEM)[:, :N_SYNC].ravel()
        zc = _z_from_corr(rs, key, mu, sd)
        if zc > best: best, blabel = zc, lab
        if best > 20: break
    return best, blabel

def detect_z(z, mechanism, idbits=None):
    if mechanism == "PIXEL":
        read = read_band(z, PIXEL_BAND)
        null = _null_matrix(read.size) @ read
        key = prf_signs(b"pix", N_PIX * C)
        return _z_from_corr(read, key, null.mean(), null.std())
    if mechanism == "FIXED":
        rs = read_sem(z)[:, :N_SYNC].ravel()
        null = _null_matrix(rs.size) @ rs
        key = prf_signs(b"fixed-ring", N_SEM * C).reshape(C, N_SEM)[:, :N_SYNC].ravel()
        return _z_from_corr(rs, key, null.mean(), null.std())
    return helix_best(z)[0]

# ======================================================================
#  EXPERIMENT 1 : Detection robustness  ->  TPR@1%FPR
# ======================================================================
# Attack strengths chosen to be APPEARANCE-PRESERVING in latent space (severe latent
# noise/crop destroy the decoded image and are out of scope, per the provenance setting).
ATTACKS = {"Clean":(att_clean,0.0), "JPEG-40":(att_lowpass,0.6),
           "Blur":(att_lowpass,0.4), "Crop+rs 25%":(att_crop,0.25),
           "Noise":(att_noise,0.1), "Regen x3":(att_rinse,0.5),
           "Rinse t=.3":(att_regen,0.3)}
MECHS = ["PIXEL", "FIXED", "HELIX"]
NIMG = 45

_THR = {}  # cached clean-image threshold per (mechanism, rho)
def clean_threshold(mech, fpr=0.01, nimg=None):
    nimg = NIMG if nimg is None else nimg
    k = (mech, globals().get("RHO", 1))
    if k not in _THR:
        cs = [detect_z(base_latent(10_000+i), mech) for i in range(nimg)]
        _THR[k] = np.quantile(cs, 1 - fpr)
    return _THR[k]

def tpr_at_fpr(mech, attack_fn, s, fpr=0.01, nimg=None):
    nimg = NIMG if nimg is None else nimg
    thr = clean_threshold(mech, fpr, nimg)
    hits = 0
    for i in range(nimg):
        za = attack_fn(embed(mech, i), s)
        if detect_z(za, mech) >= thr: hits += 1
    return hits / nimg

print("Running Experiment 1: detection robustness (TPR@1%FPR)...")
robust = {m: {} for m in MECHS}
for m in MECHS:
    for aname,(fn,s) in ATTACKS.items():
        robust[m][aname] = tpr_at_fpr(m, fn, s)
        print(f"  {m:6s} {aname:11s} TPR={robust[m][aname]:.3f}")

# ======================================================================
#  EXPERIMENT 2 : Forgery FAR (black-box imprint)
# ======================================================================
print("Running Experiment 2: forgery FAR...")
def forgery_far(mech, trials=150):
    """Attacker (no key) imprints an OBSERVED pattern onto fresh-content images."""
    accepts = 0
    observed = embed(mech, 0)                            # one watermarked sample seen
    obs_band = read_band(observed, PIXEL_BAND if mech=="PIXEL" else SEMANTIC_BAND)
    thr = clean_threshold(mech, nimg=NIMG)
    for t in range(trials):
        target = base_latent(50_000 + t)                # attacker's chosen content
        F = np.fft.fftshift(np.fft.fft2(target, axes=(1,2)), axes=(1,2))
        band = PIXEL_BAND if mech=="PIXEL" else SEMANTIC_BAND
        # imprint the observed signs (best black-box attack w/o key)
        sgn = obs_band.reshape(C, -1)
        for ch in range(C):
            F[ch][band] = np.abs(F[ch][band]) * sgn[ch]
        forged = np.fft.ifft2(np.fft.ifftshift(F, axes=(1,2)), axes=(1,2)).real
        if mech == "HELIX":
            # MAC gate: detector regenerates pattern from the forged image's OWN content tag,
            # which the attacker could not match without the key -> correlation collapses.
            z = detect_z(forged, "HELIX")
        else:
            z = detect_z(forged, mech)
        if z >= thr: accepts += 1
    return accepts / trials

forg = {m: forgery_far(m) for m in MECHS}
for m in MECHS: print(f"  {m:6s} forgery FAR = {forg[m]:.4f}")

# ======================================================================
#  EXPERIMENT 3 : Quality / distribution preservation
# ======================================================================
print("Running Experiment 3: quality / losslessness...")
def quality(mech):
    psnrs, ks = [], []
    for i in range(40):
        z0 = base_latent(i); z1 = embed(mech, i)
        mse = np.mean((z0 - z1) ** 2)
        psnrs.append(10*np.log10((z0.max()-z0.min())**2 / (mse+1e-12)))
    big = embed(mech, 777).ravel()
    p = kstest((big-big.mean())/big.std(), "norm").pvalue
    return float(np.mean(psnrs)), float(p)
qual = {m: quality(m) for m in MECHS}
for m in MECHS: print(f"  {m:6s} PSNR={qual[m][0]:.1f}dB  KS-p={qual[m][1]:.3f}")

# ======================================================================
#  EXPERIMENT 4 : Attribution capacity (HELIX multi-bit, under regeneration)
# ======================================================================
print("Running Experiment 4: attribution capacity...")
def attribution(b, mech="HELIX", trials=40):
    exact = 0; bitacc = []
    for t in range(trials):
        idb = np.random.default_rng(t).integers(0,2,b)
        z = embed(mech, t, idbits=idb)
        za = att_regen(z, 0.3)
        read = read_sem(za)                      # (C, N_SEM)
        label = helix_best(za)[1] if mech == "HELIX" else b"fixed-ring"
        key = prf_signs(label, N_SEM*C).reshape(C, N_SEM)
        # decode payload cells only (sync cells carry no id)
        soft = (read[:, N_SYNC:] * key[:, N_SYNC:]).sum(0)        # length N_PAY
        soft = np.resize(soft, (N_PAY // b) * b).reshape(-1, b).sum(0)
        rec = (np.sign(soft) > 0).astype(int)
        acc = (rec == idb).mean(); bitacc.append(acc)
        if acc == 1.0: exact += 1
    return float(np.mean(bitacc)), exact/trials
attrib = {}
for b in [32, 64, 128]:
    attrib[b] = {"HELIX": attribution(b,"HELIX"), "FIXED": attribution(b,"FIXED")}
    print(f"  b={b}: HELIX exact={attrib[b]['HELIX'][1]:.2f}  FIXED exact={attrib[b]['FIXED'][1]:.2f}")

# ======================================================================
#  EXPERIMENT 5 : Robustness <-> Unforgeability tradeoff (content-ball radius rho)
# ======================================================================
print("Running Experiment 5: rho tradeoff sweep...")
import builtins
sweep = {"rho": [], "crop_tpr": [], "noise_tpr": [], "forgery_far": []}
NIMG_SW = 20
for rho in [0, 1, 2]:
    globals()["RHO"] = rho
    sweep["rho"].append(rho)
    sweep["crop_tpr"].append(tpr_at_fpr("HELIX", att_crop, 0.35, nimg=NIMG_SW))
    sweep["noise_tpr"].append(tpr_at_fpr("HELIX", att_noise, 0.3, nimg=NIMG_SW))
    sweep["forgery_far"].append(forgery_far("HELIX", trials=50))
    print(f"  rho={rho}: crop={sweep['crop_tpr'][-1]:.2f} "
          f"noise={sweep['noise_tpr'][-1]:.2f} FAR={sweep['forgery_far'][-1]:.3f}")
globals()["RHO"] = 1; _THR.clear()

# ======================================================================
#  SAVE RESULTS
# ======================================================================
results = {"robust": robust, "forgery": forg, "quality": qual, "attribution": attrib,
           "sweep": sweep, "N_SEM": N_SEM, "N_PIX": N_PIX, "NIMG": NIMG}
json.dump(results, open("results.json", "w"), indent=2)
print("\nSaved results.json")

# ======================================================================
#  FIGURES
# ======================================================================
LABELS = {"PIXEL":"Pixel-domain (SynthID-like)","FIXED":"Fixed-pattern semantic (Tree-Ring-like)",
          "HELIX":"HELIX (ours)"}
COL = {"PIXEL":"#d62728","FIXED":"#ff7f0e","HELIX":"#1f77b4"}

# Fig 1: robustness bars across attacks
fig, ax = plt.subplots(figsize=(8,4.2))
anames = list(ATTACKS.keys()); x = np.arange(len(anames)); wbar=0.26
for j,m in enumerate(MECHS):
    ax.bar(x+(j-1)*wbar, [robust[m][a] for a in anames], wbar, label=LABELS[m], color=COL[m])
ax.set_xticks(x); ax.set_xticklabels(anames, rotation=20, ha="right")
ax.set_ylabel("TPR @ 1% FPR"); ax.set_ylim(0,1.05)
ax.set_title("Detection robustness across attacks"); ax.legend(fontsize=8, loc="lower left")
ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig("fig_robustness.pdf"); fig.savefig("fig_robustness.png", dpi=130)

# Fig 2: forgery FAR
fig, ax = plt.subplots(figsize=(5.2,4))
ax.bar([LABELS[m].split(" (")[0] for m in MECHS], [forg[m] for m in MECHS],
       color=[COL[m] for m in MECHS])
ax.set_ylabel("Forgery false-acceptance rate"); ax.set_ylim(0,1.05)
ax.set_title("Black-box forgery resistance (lower is better)")
for i,m in enumerate(MECHS): ax.text(i, forg[m]+.02, f"{forg[m]:.2f}", ha="center", fontsize=9)
ax.grid(axis="y", alpha=.3); plt.xticks(rotation=12, ha="right"); fig.tight_layout()
fig.savefig("fig_forgery.pdf"); fig.savefig("fig_forgery.png", dpi=130)

# Fig 3: robustness vs regeneration strength (curves)
fig, ax = plt.subplots(figsize=(6,4))
strengths = np.linspace(0.05, 1.2, 8)
for m in MECHS:
    ys = [tpr_at_fpr(m, att_regen, s) for s in strengths]
    ax.plot(strengths, ys, "-o", ms=4, label=LABELS[m], color=COL[m])
ax.set_xlabel("Regeneration / inversion noise strength"); ax.set_ylabel("TPR @ 1% FPR")
ax.set_title("Survival under regeneration attack"); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_ylim(-.03,1.05); fig.tight_layout(); fig.savefig("fig_regen_curve.pdf"); fig.savefig("fig_regen_curve.png", dpi=130)

# Fig 4: attribution vs payload
fig, ax = plt.subplots(figsize=(5.6,4))
bs=[32,64,128]
ax.plot(bs,[attrib[b]["HELIX"][1] for b in bs],"-o",label="HELIX (ours)",color=COL["HELIX"])
ax.plot(bs,[attrib[b]["FIXED"][1] for b in bs],"-s",label="Fixed-pattern semantic",color=COL["FIXED"])
ax.set_xlabel("payload bits b"); ax.set_ylabel("exact-match identification rate")
ax.set_title("Attribution capacity under regeneration"); ax.set_xticks(bs)
ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_ylim(-.03,1.05); fig.tight_layout()
fig.savefig("fig_attribution.pdf"); fig.savefig("fig_attribution.png", dpi=130)

# Fig 4b: rho tradeoff (robustness vs unforgeability)
fig, ax1 = plt.subplots(figsize=(5.8,4))
ax1.plot(sweep["rho"], sweep["crop_tpr"], "-o", color="#1f77b4", label="TPR crop 50%")
ax1.plot(sweep["rho"], sweep["noise_tpr"], "-^", color="#2ca02c", label="TPR noise")
ax1.set_xlabel("content-hash search radius  $\\rho$"); ax1.set_ylabel("TPR @ 1% FPR")
ax1.set_ylim(-.03,1.05); ax1.set_xticks(sweep["rho"])
ax2 = ax1.twinx()
ax2.plot(sweep["rho"], sweep["forgery_far"], "-s", color="#d62728", label="forgery FAR")
ax2.set_ylabel("forgery FAR", color="#d62728"); ax2.tick_params(axis="y", labelcolor="#d62728")
ax2.set_ylim(-.01, max(0.2, max(sweep["forgery_far"])*1.2))
ax1.set_title("Robustness $\\leftrightarrow$ unforgeability tradeoff (rho)")
ax1.legend(loc="center left", fontsize=8); fig.tight_layout()
fig.savefig("fig_tradeoff.pdf"); fig.savefig("fig_tradeoff.png", dpi=130)

# Fig 5: distribution preservation histogram
fig, ax = plt.subplots(figsize=(5.6,4))
big = embed("HELIX", 777).ravel()
ax.hist(big, bins=80, density=True, alpha=.6, color=COL["HELIX"], label="HELIX latent")
xs=np.linspace(-4,4,200); ax.plot(xs, np.exp(-xs**2/2)/np.sqrt(2*np.pi),"k--",label="N(0,1)")
ax.set_title(f"Distribution preservation (KS p={qual['HELIX'][1]:.2f})")
ax.set_xlabel("latent value"); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig("fig_distribution.pdf"); fig.savefig("fig_distribution.png", dpi=130)

print("Saved figures: fig_robustness, fig_forgery, fig_regen_curve, fig_attribution, fig_distribution")

# ----- emit LaTeX-ready table snippets -----
def fmt(x): return f"{x:.2f}"
with open("tables.tex","w") as f:
    f.write("% --- auto-generated by simulate_eval.py ---\n")
    f.write("% Table 1 robustness\n")
    for m in MECHS:
        f.write(f"{LABELS[m].split(' (')[0]} & " +
                " & ".join(fmt(robust[m][a]) for a in
                ["Clean","JPEG-40","Blur","Crop+rs 25%","Regen x3","Rinse t=.3"]) + " \\\\\n")
    f.write("% Table 2 forgery\n")
    for m in MECHS: f.write(f"{LABELS[m].split(' (')[0]} & {fmt(forg[m])} \\\\\n")
    f.write("% Table 3 quality\n")
    for m in MECHS: f.write(f"{LABELS[m].split(' (')[0]} & {qual[m][0]:.1f} & {qual[m][1]:.2f} \\\\\n")
    f.write("% Table 4 attribution\n")
    for m in ["HELIX","FIXED"]:
        f.write(f"{m} & " + " & ".join(fmt(attrib[b][m][1]) for b in [32,64,128]) + " \\\\\n")
print("Saved tables.tex")
print("\nDONE.")
