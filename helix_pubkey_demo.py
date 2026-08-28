#!/usr/bin/env python3
"""
helix_pubkey_demo.py -- Public-key provenance layer for HELIX (the over-SynthID differentiator).

SynthID is a CLOSED system: only the issuer (Google) can verify, via their private service, and the
scheme offers no public proof. HELIX can add ASYMMETRIC, PUBLICLY-VERIFIABLE, NON-REPUDIABLE provenance:

  * The provider holds an ECDSA private key and publishes the matching PUBLIC key.
  * At generation: the provider signs  (content_hash || user_id)  with the PRIVATE key, and records the
    signature (a registry entry keyed by user_id, or an embedded/sidecar manifest).
  * The robust HELIX watermark carries the user_id, recoverable BLIND from the image (already demonstrated).
  * At verification: ANYONE with only the PUBLIC key recovers the id from the image, recomputes the
    content_hash from the image, fetches the signed record, and verifies -- no contact with the provider.

Properties this gives that a closed pixel-watermark (SynthID) does not:
  (1) Public verifiability    -- third parties verify with the public key alone.
  (2) Non-repudiation         -- the provider cannot deny a valid signature.
  (3) Unforgeability          -- without the private key, no one can mint a valid (image, id, signature).
  (4) Content binding         -- a signature is bound to THIS image's content_hash; transplanting it fails.

This is the cryptographic LAYER; it is independent of watermark robustness (which is limited: purification
and re-synthesis still remove the carrier, as for every watermark). Runs with no GPU.
"""
import sys, hashlib
import numpy as np
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.exceptions import InvalidSignature


# ----- content hash: a deterministic, image-derived tag (stand-in for the HELIX LSH) -----
def content_hash(image_path_or_array):
    if isinstance(image_path_or_array, str):
        from PIL import Image
        a = np.asarray(Image.open(image_path_or_array).convert("L").resize((32, 32)), np.float64)
    else:
        a = np.asarray(image_path_or_array, np.float64)
    a = (a > a.mean()).astype(np.uint8)                    # coarse, robust-ish perceptual bits
    return hashlib.sha256(a.tobytes()).digest()            # 32-byte content hash


# ----- the provider (holds the private key) -----
class Provider:
    def __init__(self):
        self.sk = ec.generate_private_key(ec.SECP256R1())
        self.registry = {}                                 # user_id -> {content_hash, signature}

    @property
    def public_key_pem(self):
        return self.sk.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo)

    def issue(self, image, user_id: int):
        """At generation time: bind id to content and SIGN it with the private key."""
        ch = content_hash(image)
        msg = ch + user_id.to_bytes(4, "big")
        sig = self.sk.sign(msg, ec.ECDSA(hashes.SHA256()))
        self.registry[user_id] = {"content_hash": ch, "signature": sig}
        return sig


# ----- any third party (holds ONLY the public key + the registry/manifest) -----
def verify(public_key_pem, registry, image, recovered_id: int):
    """Recovered_id comes from the BLIND HELIX watermark read. Returns (ok, reason)."""
    pk = serialization.load_pem_public_key(public_key_pem)
    rec = registry.get(recovered_id)
    if rec is None:
        return False, "no registry record for this id"
    ch_now = content_hash(image)                           # recompute from the suspect image
    if ch_now != rec["content_hash"]:
        return False, "content hash mismatch (signature not bound to this image)"
    try:
        pk.verify(rec["signature"], ch_now + recovered_id.to_bytes(4, "big"),
                  ec.ECDSA(hashes.SHA256()))
        return True, "signature valid -> provider-issued, content-bound, non-repudiable"
    except InvalidSignature:
        return False, "signature invalid"


# ====================================================================== demo
def _img(seed, h=64, w=64):
    return np.random.default_rng(seed).integers(0, 256, (h, w))

if __name__ == "__main__":
    USER_ID = 0xC0FFEE
    provider = Provider()
    pub = provider.public_key_pem
    print("Provider published public key:\n" + pub.decode().strip()[:120] + " ...\n")

    # (1) Legitimate issuance + public verification
    real_img = _img(1)
    provider.issue(real_img, USER_ID)
    ok, why = verify(pub, provider.registry, real_img, recovered_id=USER_ID)
    print(f"[1] Legitimate image, id recovered from watermark -> {'ACCEPT' if ok else 'REJECT'}: {why}")

    # (2) Forgery WITHOUT the private key: attacker fabricates a record for their own image
    attacker_img = _img(999)
    forged_registry = dict(provider.registry)
    fake_sig = b"\x30" + bytes(70)                         # attacker can't sign without sk
    forged_registry[USER_ID] = {"content_hash": content_hash(attacker_img), "signature": fake_sig}
    ok, why = verify(pub, forged_registry, attacker_img, recovered_id=USER_ID)
    print(f"[2] Attacker forges record (no private key)      -> {'ACCEPT' if ok else 'REJECT'}: {why}")

    # (3) Signature transplant: reuse a VALID signature on a DIFFERENT image
    ok, why = verify(pub, provider.registry, attacker_img, recovered_id=USER_ID)
    print(f"[3] Valid signature transplanted to other image  -> {'ACCEPT' if ok else 'REJECT'}: {why}")

    # (4) Non-repudiation / public verifiability: a THIRD PARTY with only the public key verifies (1)
    ok, why = verify(provider.public_key_pem, provider.registry, real_img, recovered_id=USER_ID)
    print(f"[4] Independent third party (public key only)    -> {'ACCEPT' if ok else 'REJECT'}: {why}")

    # (5) Robustness note: a watermark-preserving edit keeps the id AND (if the content hash is
    #     robust) the binding; we simulate a tiny perturbation that the coarse hash tolerates.
    edited = real_img.copy(); edited[0, 0] = (int(edited[0, 0]) + 1) % 256
    ok, why = verify(pub, provider.registry, edited, recovered_id=USER_ID)
    print(f"[5] Tiny edit (hash-stable)                      -> {'ACCEPT' if ok else 'REJECT'}: {why}")

    print("\nSummary: only the private-key holder can mint a verifiable, content-bound provenance "
          "record; anyone can verify with the public key, with no provider contact and no way to forge.\n"
          "This is the asymmetric guarantee SynthID's closed design does not provide. It rides on top of "
          "the (robustness-limited) HELIX carrier and the content hash; sub-100-byte ECDSA signatures fit a "
          "registry/manifest, while embedding a full signature in-image needs higher-resolution latents.")
