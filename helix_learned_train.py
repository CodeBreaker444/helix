#!/usr/bin/env python3
"""
helix_learned_train.py -- Train HELIX's learned watermark layer (the robust, pluggable encoder/extractor).

Why this exists: the training-free HELIX is fragile to crop/resize/color edits. A learned encoder+extractor
trained THROUGH a differentiable augmentation layer learns invariance to exactly those edits (the SynthID
recipe), while the HELIX crypto (content-binding MAC + ECDSA) keeps operating on the recovered bits.
Crop robustness specifically is driven by three ops, over-weighted during training: `crop` (resized crop),
`cutout` (occlude regions -> forces redundancy), and `fragment` (keep only a sub-window at native size ->
decode from a PARTIALLY VISIBLE watermark). Their per-op bit-accuracy is printed at every eval so you can
watch crop robustness improve directly.

Design goals baked in here:
  * PREDICTABLE: a `smoke_test()` runs the entire pipeline (encode->augment->extract->loss->backward->eval)
    in seconds on CPU, so you find shape/logic bugs BEFORE spending GPU hours. Run it first, every time.
  * MEASURED: every `eval_every` epochs we report per-augmentation bit-accuracy, PSNR, and a GOOD/NOT-YET
    verdict, and checkpoint the best model -- so you can stop as soon as it's good enough.
  * FAST DETECTION: the extractor is a small strided-CNN with global pooling (crop-robust by construction);
    detection is a single forward pass (we print ms/image). It does NOT do diffusion inversion.

Usage (Colab):  configure CFG, then `smoke_test()`  ->  `train()`.
"""
import os, io, time, math, random
from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================== config
@dataclass
class Config:
    msg_bits: int = 64            # payload carried (HELIX: ECC(content_hash || id)); generic random bits in training
    img_size: int = 128           # train at 128, optionally fine-tune at 256
    enc_hidden: int = 64
    dec_hidden: int = 48          # keep the DETECTOR small -> fast
    res_scale: float = 6.0        # bound on watermark residual (/255 after tanh). 2=too faint to learn; 6-8 works
    crop_scale: tuple = (0.25, 1.0)   # RandomResizedCrop AREA fraction; (0.08,1.0)=very aggressive, (0.7,1.0)=mild
    crop_ratio: tuple = (0.75, 1.333) # aspect-ratio range for the crop
    batch: int = 16
    epochs: int = 300
    lr: float = 2e-4
    img_loss_w: float = 1.5       # fidelity weight (raise if watermark too visible, lower if bits won't learn)
    ssim_loss_w: float = 0.0      # perceptual fidelity: (1-SSIM) term. >0 raises SSIM (less visible mark); try 0.2
    msg_loss_w: float = 1.0
    eval_every: int = 10
    target_bitacc: float = 0.97   # "good enough" bit accuracy on the WORST augmentation
    target_psnr: float = 33.0     # "good enough" fidelity (dB)
    data_dir: str = ""            # training images (ImageFolder: data/all/*.jpg); empty -> FakeData
    val_dir: str = ""             # HELD-OUT eval images (ImageFolder); empty -> falls back to data_dir
    out_dir: str = "runs/helix_learned"
    resume: str = ""              # path to a .pt checkpoint to warm-start from (fine-tuning); empty = fresh
    amp: bool = True
    num_workers: int = 2
    seed: int = 0
    log: bool = True              # tee all training output to out_dir/logs/train_<timestamp>.log

CFG = Config()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================== logging (tee stdout -> timestamped file)
import sys as _sys, datetime as _dt, traceback as _tb

class _Tee:
    def __init__(self, path):
        self.file = open(path, "a", buffering=1); self.stdout = _sys.stdout
    def write(self, s): self.stdout.write(s); self.file.write(s)
    def flush(self): self.stdout.flush(); self.file.flush()
    def close(self):
        try: self.file.close()
        except Exception: pass

def start_logging(out_dir, name="train"):
    """Tee all stdout to out_dir/logs/<name>_<timestamp>.log. Returns (tee, path)."""
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, "logs", f"{name}_{ts}.log")
    tee = _Tee(path); _sys.stdout = tee
    print(f"=== run log started {ts} -> {path} ===")
    return tee, path


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ============================================================== models
class ConvBNReLU(nn.Module):
    def __init__(self, i, o, k=3, s=1):
        super().__init__()
        self.c = nn.Conv2d(i, o, k, s, k // 2)
        self.n = nn.BatchNorm2d(o)
    def forward(self, x): return F.relu(self.n(self.c(x)), inplace=True)


class Encoder(nn.Module):
    """image (B,3,H,W) + message (B,L) -> watermarked image (B,3,H,W). HiDDeN-style tile+concat."""
    def __init__(self, cfg: Config):
        super().__init__()
        h, L = cfg.enc_hidden, cfg.msg_bits
        self.pre = ConvBNReLU(3, h)
        self.body = nn.Sequential(ConvBNReLU(h, h), ConvBNReLU(h, h), ConvBNReLU(h, h))
        self.after = nn.Sequential(ConvBNReLU(h + L + 3, h), ConvBNReLU(h, h))
        self.out = nn.Conv2d(h, 3, 1)
        self.res_scale = cfg.res_scale
        self.L = L
    def forward(self, x, m):                       # x in [0,1], m in {0,1}
        feat = self.body(self.pre(x))
        B, _, H, W = x.shape
        msg_map = m.view(B, self.L, 1, 1).expand(B, self.L, H, W)
        feat = self.after(torch.cat([feat, msg_map, x], dim=1))
        res = torch.tanh(self.out(feat)) * (self.res_scale / 255.0)   # small bounded residual
        return torch.clamp(x + res, 0.0, 1.0)


class Extractor(nn.Module):
    """watermarked/attacked image -> message logits. Small + strided + global-pool => fast & crop-robust."""
    def __init__(self, cfg: Config):
        super().__init__()
        h = cfg.dec_hidden
        self.body = nn.Sequential(
            ConvBNReLU(3, h),
            ConvBNReLU(h, h, s=2), ConvBNReLU(h, h, s=2),
            ConvBNReLU(h, 2 * h, s=2), ConvBNReLU(2 * h, 2 * h, s=2),
            ConvBNReLU(2 * h, 2 * h),
        )
        self.head = nn.Linear(2 * h, cfg.msg_bits)
    def forward(self, x):
        h = self.body(x)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)   # global pool -> translation/crop robust
        return self.head(h)                          # logits (B, L)


# ============================================================== differentiable augmentation layer
class Augment(nn.Module):
    """Each op is differentiable so gradients teach the nets to be invariant. Images in [0,1]."""
    def __init__(self, crop_scale=(0.25, 1.0), crop_ratio=(0.75, 1.333), jpeg_quality=(30, 95)):
        super().__init__()
        k = torch.tensor([1., 4., 6., 4., 1.]); k = (k[:, None] * k[None, :]); k = k / k.sum()
        self.register_buffer("gk", k.view(1, 1, 5, 5))
        self.crop_scale = crop_scale     # AREA fraction range, like torchvision RandomResizedCrop(scale=...)
        self.crop_ratio = crop_ratio     # aspect-ratio range
        self.jpeg_quality = jpeg_quality # JPEG quality range sampled during training
        # 8x8 orthonormal DCT-II matrix (D @ X @ D.T = 2D DCT) for the differentiable JPEG
        nn_ = torch.arange(8).float(); kk = nn_.view(8, 1)
        D = torch.cos(math.pi * (2 * nn_ + 1) * kk / 16) * math.sqrt(2.0 / 8)
        D[0] *= 1 / math.sqrt(2)
        self.register_buffer("dctm", D)
        # standard JPEG luminance quantization table (quality 50)
        self.register_buffer("q50", torch.tensor([
            [16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],
            [14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
            [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]], dtype=torch.float32))

    def _grid(self, x, theta):
        g = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, g, align_corners=False, padding_mode="border")

    def crop(self, x, scale=None, ratio=None):
        """Differentiable RandomResizedCrop: sample a crop of `scale` AREA fraction and random aspect
        `ratio`, then resize it back to full (affine grid_sample). Aspect-ratio varies (unlike a plain zoom).
        Aggressiveness is set by `crop_scale` in Config, e.g. (0.08,1.0) very aggressive, (0.7,1.0) mild."""
        smin, smax = scale if scale is not None else self.crop_scale
        rmin, rmax = ratio if ratio is not None else self.crop_ratio
        area = random.uniform(smin, smax)
        r = math.exp(random.uniform(math.log(rmin), math.log(rmax)))   # aspect ratio
        wf = min(1.0, math.sqrt(area * r))                             # width  fraction sampled
        hf = min(1.0, math.sqrt(area / r))                             # height fraction sampled
        th = torch.zeros(x.size(0), 2, 3, device=x.device)
        th[:, 0, 0] = wf; th[:, 1, 1] = hf
        th[:, 0, 2] = random.uniform(-(1 - wf), (1 - wf))              # random crop position
        th[:, 1, 2] = random.uniform(-(1 - hf), (1 - hf))
        return self._grid(x, th)

    def rotate(self, x, deg=None):
        a = math.radians(deg if deg is not None else random.uniform(-15, 15))
        th = torch.tensor([[math.cos(a), -math.sin(a), 0],
                           [math.sin(a),  math.cos(a), 0]], device=x.device).float()
        return self._grid(x, th.unsqueeze(0).repeat(x.size(0), 1, 1))

    def resize(self, x, f=None):
        f = f if f is not None else random.uniform(0.5, 0.9)
        H, W = x.shape[2:]
        y = F.interpolate(x, scale_factor=f, mode="bilinear", align_corners=False)
        return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)

    def blur(self, x):
        gk = self.gk.expand(3, 1, 5, 5)
        return F.conv2d(x, gk, padding=2, groups=3)

    def noise(self, x, std=None):
        return torch.clamp(x + torch.randn_like(x) * (std if std is not None else random.uniform(0.02, 0.06)), 0, 1)

    def color(self, x):                              # brightness / contrast / saturation
        b = random.uniform(-0.15, 0.15); c = random.uniform(0.7, 1.3); s = random.uniform(0.6, 1.4)
        x = torch.clamp(x * c + b, 0, 1)
        gray = x.mean(1, keepdim=True)
        return torch.clamp(gray + (x - gray) * s, 0, 1)

    def _real_jpeg_st(self, x, q):
        """TRUE JPEG (PIL: YCbCr + 4:2:0 chroma subsampling + luma/chroma tables) via a straight-through
        estimator: forward = real JPEG, gradient = identity. This is what actually makes the mark survive
        REAL JPEG; the block-DCT proxy alone (below) does not match PIL's pipeline."""
        from PIL import Image
        with torch.no_grad():
            out = torch.empty_like(x)
            xb = (x.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            for i in range(x.size(0)):
                buf = io.BytesIO(); Image.fromarray(xb[i]).save(buf, format="JPEG", quality=int(q)); buf.seek(0)
                r = np.asarray(Image.open(buf).convert("RGB"), np.float32) / 255.0
                out[i] = torch.from_numpy(r).permute(2, 0, 1).to(x.device, x.dtype)
        return x + (out - x).detach()                # straight-through: forward=out, grad flows as identity

    def jpeg(self, x, quality=None):                 # HYBRID: half REAL JPEG (straight-through), half diff block-DCT
        q = quality if quality is not None else random.uniform(*self.jpeg_quality)
        if random.random() < 0.5:                    # REAL JPEG -> true robustness (matches PIL, incl. chroma subsampling)
            return self._real_jpeg_st(x, q)
        with torch.cuda.amp.autocast(enabled=False):
            x = x.float(); B, C, H, W = x.shape
            ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
            if ph or pw: x = F.pad(x, (0, pw, 0, ph), mode="replicate")
            Hp, Wp = x.shape[2:]
            px = (x * 255.0 - 128.0).reshape(B, C, Hp // 8, 8, Wp // 8, 8)     # 8x8 blocks, shifted
            D = self.dctm
            Y = torch.einsum("pi,bchiwj,qj->bchpwq", D, px, D)                 # forward DCT: D X D^T
            s = 5000.0 / q if q < 50 else 200.0 - 2.0 * q                      # quality -> scale
            Q = torch.clamp(torch.floor((self.q50 * s + 50) / 100), 1, 255).view(1, 1, 1, 8, 1, 8)
            Yq = Y / Q
            Yq = Yq + (torch.round(Yq) - Yq).detach()                          # straight-through rounding
            Yd = Yq * Q
            Xr = torch.einsum("pi,bchpwq,qj->bchiwj", D, Yd, D)                # inverse DCT: D^T Y D
            out = ((Xr.reshape(B, C, Hp, Wp) + 128.0) / 255.0)[:, :, :H, :W]
            return torch.clamp(out, 0.0, 1.0)

    # ---- PARTIAL-VISIBILITY ops: force decoding the message from an incomplete watermark ----
    def cutout(self, x, max_frac=0.4):
        """Occlude 1-3 random rectangles (content + its watermark REMOVED) -> demands redundancy."""
        B, _, H, W = x.shape
        mask = torch.ones(B, 1, H, W, device=x.device)
        for _ in range(random.randint(1, 3)):
            ch = random.randint(H // 8, max(H // 8 + 1, int(H * max_frac)))
            cw = random.randint(W // 8, max(W // 8 + 1, int(W * max_frac)))
            t = random.randint(0, H - ch); l = random.randint(0, W - cw)
            mask[:, :, t:t + ch, l:l + cw] = 0.0
        return x * mask + (1.0 - mask) * random.random()      # occlude with a random flat value

    def fragment(self, x, frac=None):
        """TRUE crop: keep only a sub-window at its NATIVE (smaller) size -- no resize back.
        Only part of the watermark survives, and the detector must read it from the fragment."""
        frac = frac if frac is not None else random.uniform(0.35, 0.7)
        B, _, H, W = x.shape
        ch, cw = max(8, int(H * frac)), max(8, int(W * frac))
        t = random.randint(0, H - ch); l = random.randint(0, W - cw)
        return x[:, :, t:t + ch, l:l + cw]                    # extractor is fully-conv + global-pool -> ok

    OPS = ["identity", "crop", "fragment", "cutout", "resize", "rotate", "blur", "noise", "color", "jpeg"]
    # crop-family is over-weighted in training because crop robustness is the hardest / most-wanted property
    WEIGHTS = {"identity": 1, "crop": 3, "fragment": 3, "cutout": 2, "resize": 2,
               "rotate": 1, "blur": 2, "noise": 1, "color": 1, "jpeg": 4}   # jpeg 4 (real JPEG, the worst op)
    def apply(self, x, kind):
        if kind == "identity": return x
        return getattr(self, kind)(x)
    def random_apply(self, x):
        ops = list(self.WEIGHTS); w = [self.WEIGHTS[o] for o in ops]
        return self.apply(x, random.choices(ops, weights=w, k=1)[0])


# ============================================================== data
_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".ppm", ".pgm")


class _ImageList(torch.utils.data.Dataset):
    """Recursively lists every image under `root`, ignoring hidden dirs (e.g. Jupyter's
    .ipynb_checkpoints). Works whether images sit in root/ or root/<subfolder>/ — no class
    structure required, so a stray empty folder can never crash it like ImageFolder does."""
    def __init__(self, root, tf):
        self.files, self.tf = [], tf
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if not d.startswith(".")]          # prune hidden dirs in-place
            for f in fn:
                if f.lower().endswith(_IMG_EXTS):
                    self.files.append(os.path.join(dp, f))
        self.files.sort()
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(self.files[i]).convert("RGB")), 0


def make_loader(cfg: Config, train=True):
    from torch.utils.data import DataLoader
    from torchvision import transforms
    # train -> data_dir ; eval -> val_dir if set, else fall back to data_dir (with a warning)
    directory = cfg.data_dir
    if not train and getattr(cfg, "val_dir", ""):
        directory = cfg.val_dir
    tf = transforms.Compose([transforms.Resize((cfg.img_size, cfg.img_size)), transforms.ToTensor()])
    if directory:                                                    # a real folder was requested
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"[data] data_dir={directory!r} is not a directory")
        ds = _ImageList(directory, tf)
        if len(ds) == 0:                                             # fail loud — never silently fake it
            raise RuntimeError(f"[data] no images found under {directory!r} "
                               f"(searched recursively, hidden dirs skipped)")
        print(f"[data] loaded {len(ds)} images from {directory!r}")
        if not train and not getattr(cfg, "val_dir", ""):
            print("[data] WARNING: no val_dir -> evaluating on TRAINING images (set val_dir for a "
                  "held-out split before reporting generalization numbers).")
    else:                                                            # explicit dev mode only
        import torchvision
        print("[data] no data_dir set -> torchvision.FakeData (dev smoke-test only, will NOT learn)")
        ds = torchvision.datasets.FakeData(size=256, image_size=(3, cfg.img_size, cfg.img_size), transform=tf)
    return DataLoader(ds, batch_size=cfg.batch, shuffle=train, num_workers=cfg.num_workers, drop_last=True)


def rand_msg(b, L, device): return torch.randint(0, 2, (b, L), device=device).float()
def psnr(a, b): return 10 * math.log10(1.0 / (F.mse_loss(a, b).item() + 1e-12))

_SSIM_WIN = {}
def ssim(x, y, ws=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    """Differentiable mean SSIM on images in [0,1]. Used as a metric and (optionally) a fidelity loss, since
    L2/PSNR does not penalize the locally-concentrated, structured residual that lowers perceived quality."""
    ch, dev, dt = x.size(1), x.device, x.dtype
    key = (ws, ch, dev, dt)
    if key not in _SSIM_WIN:
        c = torch.arange(ws, device=dev, dtype=dt) - ws // 2
        g = torch.exp(-(c ** 2) / (2 * sigma ** 2)); g = g / g.sum()
        _SSIM_WIN[key] = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0).expand(ch, 1, ws, ws).contiguous()
    w, p = _SSIM_WIN[key], ws // 2
    mx = F.conv2d(x, w, padding=p, groups=ch); my = F.conv2d(y, w, padding=p, groups=ch)
    sx = F.conv2d(x * x, w, padding=p, groups=ch) - mx * mx
    sy = F.conv2d(y * y, w, padding=p, groups=ch) - my * my
    sxy = F.conv2d(x * y, w, padding=p, groups=ch) - mx * my
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sx + sy + C2))).mean()


# ============================================================== eval
@torch.no_grad()
def evaluate(enc, ext, aug, cfg, val_batches, draws=5):
    """Low-noise eval: averages each op's bit-accuracy over ALL val batches AND `draws` random
    augmentation draws (crop scale, jpeg strength, etc. are random each draw). Pass val_batches as a
    LIST of image tensors. This makes the per-op curves and `worst-bitacc` stable/trustworthy."""
    enc.eval(); ext.eval()
    x0 = val_batches[0].to(DEVICE); m0 = rand_msg(x0.size(0), cfg.msg_bits, DEVICE)
    wm0 = enc(x0, m0); fid = psnr(wm0, x0); ss = ssim(wm0, x0).item()
    t = time.time(); _ = ext(wm0)
    if DEVICE == "cuda": torch.cuda.synchronize()
    ms = (time.time() - t) * 1000 / x0.size(0)
    acc = {op: [] for op in Augment.OPS}
    for xb in val_batches:
        x = xb.to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE); wm = enc(x, m)
        for op in Augment.OPS:
            n = 1 if op == "identity" else draws          # identity is deterministic
            for _ in range(n):
                pred = (torch.sigmoid(ext(aug.apply(wm, op))) > 0.5).float()
                acc[op].append((pred == m).float().mean().item())
    rows = {op: float(np.mean(v)) for op, v in acc.items()}
    worst = min(rows.values())
    good = (worst >= cfg.target_bitacc) and (fid >= cfg.target_psnr)
    enc.train(); ext.train()
    return {"psnr": fid, "ssim": ss, "ms_per_img": ms, "bitacc": rows, "worst": worst, "good": good}


def _print_eval(epoch, r):
    print(f"\n[eval @ epoch {epoch}]  PSNR={r['psnr']:.1f} dB  SSIM={r.get('ssim',0):.3f}  "
          f"detect={r['ms_per_img']:.2f} ms/img   "
          f"worst-bitacc={r['worst']:.3f}   {'>>> GOOD ENOUGH' if r['good'] else 'not yet'}")
    print("   " + "  ".join(f"{k}:{v:.3f}" for k, v in r["bitacc"].items()))


# ============================================================== train
def build(cfg=CFG):
    set_seed(cfg.seed)
    enc, ext = Encoder(cfg).to(DEVICE), Extractor(cfg).to(DEVICE)
    pe = sum(p.numel() for p in enc.parameters()); px = sum(p.numel() for p in ext.parameters())
    print(f"[model] encoder {pe/1e6:.2f}M params | extractor {px/1e6:.2f}M params (the fast detector)")
    return enc, ext


def train(cfg=CFG):
    os.makedirs(cfg.out_dir, exist_ok=True)
    if not getattr(cfg, "log", True):
        return _train_impl(cfg)
    tee, logpath = start_logging(cfg.out_dir, "train")
    try:
        print(f"[config] {cfg.__dict__}")
        print(f"[device] {DEVICE}")
        return _train_impl(cfg)
    except Exception:
        print("!!! training crashed:\n" + _tb.format_exc()); raise
    finally:
        print(f"[log] full transcript: {logpath}")
        print(f"=== run log ended {_dt.datetime.now().strftime('%Y%m%d_%H%M%S')} ===")
        _sys.stdout = tee.stdout; tee.close()


def _train_impl(cfg=CFG):
    os.makedirs(cfg.out_dir, exist_ok=True)
    enc, ext = build(cfg)
    if getattr(cfg, "resume", "") and os.path.exists(cfg.resume):
        ck = torch.load(cfg.resume, map_location=DEVICE)
        enc.load_state_dict(ck["enc"]); ext.load_state_dict(ck["ext"])
        print(f"[resume] warm-started from {cfg.resume} (fine-tuning)")
    aug = Augment(cfg.crop_scale, cfg.crop_ratio).to(DEVICE)
    print(f"[aug] RandomResizedCrop scale={cfg.crop_scale} ratio={cfg.crop_ratio} | "
          f"crop-family weight = {sum(Augment.WEIGHTS[o] for o in ['crop','fragment','cutout'])}/"
          f"{sum(Augment.WEIGHTS.values())} of samples")
    opt = torch.optim.Adam(list(enc.parameters()) + list(ext.parameters()), lr=cfg.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and DEVICE == "cuda"))
    loader = make_loader(cfg, train=True)
    vl = make_loader(cfg, train=False)
    val_batches = [b[0] for i, b in enumerate(vl) if i < 8]   # ~8 batches -> stable, low-noise eval

    best = -1.0
    for epoch in range(cfg.epochs):
        enc.train(); ext.train(); t0 = time.time(); ml = il = 0.0; nb = 0
        for batch in loader:
            x = batch[0].to(DEVICE); m = rand_msg(x.size(0), cfg.msg_bits, DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.amp and DEVICE == "cuda")):
                wm = enc(x, m)
                att = aug.random_apply(wm)              # robustness comes from training THROUGH this
                logits = ext(att)
                loss_msg = F.binary_cross_entropy_with_logits(logits, m)
                loss_img = F.mse_loss(wm, x)
                loss = cfg.msg_loss_w * loss_msg + cfg.img_loss_w * loss_img
                if getattr(cfg, "ssim_loss_w", 0.0) > 0:      # perceptual fidelity term (raise SSIM)
                    loss = loss + cfg.ssim_loss_w * (1.0 - ssim(wm, x))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ml += loss_msg.item(); il += loss_img.item(); nb += 1
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            r = evaluate(enc, ext, aug, cfg, val_batches)
            print(f"epoch {epoch:3d}  msg_loss={ml/nb:.4f}  img_loss={il/nb:.4f}  ({time.time()-t0:.1f}s)", end="")
            _print_eval(epoch, r)
            torch.save({"enc": enc.state_dict(), "ext": ext.state_dict(), "cfg": cfg.__dict__, "eval": r},
                       os.path.join(cfg.out_dir, "last.pt"))
            score = r["worst"] + 0.01 * r["psnr"]
            if score > best:
                best = score
                torch.save({"enc": enc.state_dict(), "ext": ext.state_dict(), "cfg": cfg.__dict__, "eval": r},
                           os.path.join(cfg.out_dir, "best.pt"))
                print(f"   * saved best (worst-bitacc {r['worst']:.3f}, PSNR {r['psnr']:.1f})")
            if r["good"]:
                print("   target metrics reached; you can stop training here.")
    print("done. best checkpoint:", os.path.join(cfg.out_dir, "best.pt"))


# ============================================================== fast detection (deployment)
@torch.no_grad()
def detect(ext, image_chw_01, msg_bits):
    """image_chw_01: (3,H,W) float in [0,1]. Returns recovered bits (np.uint8). Single forward pass."""
    ext.eval()
    x = image_chw_01.unsqueeze(0).to(next(ext.parameters()).device)
    bits = (torch.sigmoid(ext(x)) > 0.5).float().cpu().numpy().astype("uint8")[0]
    return bits   # feed into HELIX ecc_decode + MAC + ECDSA verify (see helix_mlx_flux.py / helix_pubkey_demo.py)


# ============================================================== smoke test  (RUN THIS FIRST, EVERY TIME)
def smoke_test():
    print("=== SMOKE TEST (tiny, CPU-ok) — verifies the full pipeline before any long run ===")
    cfg = Config(msg_bits=16, img_size=32, batch=4, epochs=2, eval_every=1, enc_hidden=16, dec_hidden=16,
                 num_workers=0, amp=False)
    global DEVICE
    enc, ext = build(cfg); aug = Augment(cfg.crop_scale, cfg.crop_ratio).to(DEVICE)
    opt = torch.optim.Adam(list(enc.parameters()) + list(ext.parameters()), lr=1e-3)
    x = torch.rand(cfg.batch, 3, cfg.img_size, cfg.img_size, device=DEVICE)
    for step in range(3):
        m = rand_msg(cfg.batch, cfg.msg_bits, DEVICE)
        wm = enc(x, m); att = aug.random_apply(wm); logits = ext(att)
        loss = F.binary_cross_entropy_with_logits(logits, m) + cfg.img_loss_w * F.mse_loss(wm, x)
        opt.zero_grad(); loss.backward(); opt.step()
    # every augmentation must run + produce finite bit-accuracy and the detector must be fast
    r = evaluate(enc, ext, aug, cfg, [x.cpu(), x.cpu()], draws=2)
    assert all(np.isfinite(v) for v in r["bitacc"].values()), "non-finite bit-accuracy"
    assert wm.shape == x.shape, "encoder changed image shape"
    print(f"  ok: all {len(Augment.OPS)} augmentations run; detector {r['ms_per_img']:.2f} ms/img; "
          f"loss finite; shapes match.")
    print("=== SMOKE TEST PASSED — safe to run train() ===\n")
    return True


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Train the HELIX learned watermark (logs to out_dir/logs/).")
    ap.add_argument("--smoke", action="store_true", help="run the fast pipeline check and exit")
    ap.add_argument("--data", default="data", help="training images (ImageFolder: data/<class>/*.jpg)")
    ap.add_argument("--val", default="data_val", help="held-out eval images")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--msg-bits", type=int, default=32)
    ap.add_argument("--res-scale", type=float, default=8.0, help="residual cap in /255 (fidelity vs robustness)")
    ap.add_argument("--ssim-loss-w", type=float, default=0.0, help="perceptual fidelity weight (raises SSIM); try 0.2")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--out", default="runs/helix_learned")
    ap.add_argument("--resume", default="", help="warm-start from a .pt checkpoint")
    ap.add_argument("--no-log", action="store_true", help="disable file logging (e.g. if your notebook logs)")
    a = ap.parse_args()
    if a.smoke:
        smoke_test()
    else:
        os.system(f"find {a.data} {a.val} -name .ipynb_checkpoints -type d -prune -exec rm -rf {{}} + 2>/dev/null")
        cfg = Config(data_dir=a.data, val_dir=a.val, epochs=a.epochs, msg_bits=a.msg_bits,
                     res_scale=a.res_scale, ssim_loss_w=a.ssim_loss_w, eval_every=a.eval_every,
                     out_dir=a.out, resume=a.resume, log=not a.no_log)
        n = len(make_loader(cfg, train=True).dataset)
        assert n > 100, f"only {n} images loaded from '{a.data}' -- check data/all/ structure (need thousands)"
        print(f"[data] {n} training images loaded")
        train(cfg)
