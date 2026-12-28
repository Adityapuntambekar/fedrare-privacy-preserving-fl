"""
Lock 1: a decryption key that no single hospital holds.

FedRare first used one CKKS key shared by all hospitals, so any hospital that
got hold of another's ciphertext (for example with the server's help) could
open it. Here the key is split with threshold CKKS (OpenFHE, "n out of n"):
every hospital makes its own secret share, and a ciphertext opens only when
ALL hospitals add their piece. No party ever holds the whole key.

Key ceremony. Hospital 1 publishes a public key; each next hospital folds in
its own secret and passes the result on; the last result is the joint public
key everyone encrypts with. Only public keys travel.

Opening a total. Each hospital computes an opening piece from the encrypted
total and its share. The pieces pass through the server, which could combine
them, so they are sealed (AES-256-GCM) under a channel key that the hospitals
share among themselves. The channel key opens no update.

What this does and does not give:
  + one hospital, or the server together with up to n-2 hospitals, cannot open
    another hospital's update
  - n-1 hospitals can always subtract their own parts from the total and are
    left with the last hospital's part. No aggregation scheme prevents that;
    the noise of lock 2 still covers it (audit/dp.py, `coalition`)
  - all hospitals must be online to open a round
  - the server is assumed to follow the protocol (honest but curious). A server
    that forges ciphertexts would need signatures to be caught; not built here
  - one key serves ONE training. Every opening piece gives away a little about
    the share behind it. OpenFHE hides that with noise of a fixed size, which its
    developers call enough for a limited number of openings, "in the hundreds",
    and not a proof. So a key opens at most MAX_OPENINGS totals and
    claim() refuses a key folder that has already been used

Write one key folder per hospital:  python -m locks.split_key --hospitals 4
"""

import argparse
import os
import secrets
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from openfhe import (BINARY, CCParamsCKKSRNS, DeserializeCiphertextString, DeserializeCryptoContextString,
                     DeserializePrivateKeyString, DeserializePublicKeyString, GenCryptoContext,
                     PKESchemeFeature, SecurityLevel, Serialize)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY_DIR = os.path.join(ROOT, "keys", "split")        # keys/ is git-ignored
SLOTS = 4096
SCALE_BITS, FIRST_BITS = 50, 60
MAX_OPENINGS = 128   # per key; one training needs 100
LIMIT = 200.0        # largest value that may be encrypted (the modulus leaves room for about 500)


def make_context():
    """CKKS for additions only, 128-bit security, ring dimension 8192."""
    p = CCParamsCKKSRNS()
    p.SetMultiplicativeDepth(0)
    p.SetScalingModSize(SCALE_BITS)
    p.SetFirstModSize(FIRST_BITS)
    p.SetBatchSize(SLOTS)
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    return enable(GenCryptoContext(p))


def enable(cc):
    for f in (PKESchemeFeature.PKE, PKESchemeFeature.KEYSWITCH, PKESchemeFeature.LEVELEDSHE,
              PKESchemeFeature.ADVANCEDSHE, PKESchemeFeature.MULTIPARTY):
        cc.Enable(f)
    return cc


@dataclass
class HospitalKey:
    """What one hospital stores: its own share, the joint public key, the channel key."""
    index: int
    n: int
    cc: object
    share: object
    public: object
    channel: bytes
    openings: int = 0

    def encrypt(self, values):
        v = np.asarray(values, float)
        if v.size > SLOTS:
            raise ValueError(f"{v.size} values do not fit in one ciphertext ({SLOTS})")
        if not np.isfinite(v).all() or np.abs(v).max() > LIMIT:
            raise ValueError(f"values must be finite and at most {LIMIT} in size")
        return Serialize(self.cc.Encrypt(self.public, self.cc.MakeCKKSPackedPlaintext(v.tolist())), BINARY)

    def open_piece(self, blob, tag):
        """This hospital's sealed opening piece for one ciphertext. `tag` names the round."""
        if self.openings >= MAX_OPENINGS:
            raise RuntimeError(f"this key has opened {MAX_OPENINGS} totals; run a new key ceremony")
        self.openings += 1
        ct = DeserializeCiphertextString(blob, BINARY)
        f = self.cc.MultipartyDecryptLead if self.index == 0 else self.cc.MultipartyDecryptMain
        nonce = secrets.token_bytes(12)
        return nonce + AESGCM(self.channel).encrypt(nonce, Serialize(f([ct], self.share)[0], BINARY),
                                                    f"{tag}|{self.index}".encode())

    def combine(self, pieces, size, tag):
        """Opens a ciphertext from the sealed pieces of ALL hospitals, in hospital order."""
        if len(pieces) != self.n:
            raise ValueError(f"need the pieces of all {self.n} hospitals, got {len(pieces)}")
        parts = [DeserializeCiphertextString(AESGCM(self.channel).decrypt(p[:12], p[12:], f"{tag}|{i}".encode()), BINARY)
                 for i, p in enumerate(pieces)]
        out = self.cc.MultipartyDecryptFusion(parts)
        out.SetLength(size)
        return np.array(out.GetRealPackedValue())


def add(cc, blobs):
    """The server's only job: add ciphertexts. Needs no key."""
    total = None
    for b in blobs:
        ct = DeserializeCiphertextString(b, BINARY)
        total = ct if total is None else cc.EvalAdd(total, ct)
    return Serialize(total, BINARY)


def ceremony(n):
    """Key ceremony for n hospitals, run in one process. Returns (context, [HospitalKey])."""
    if n < 2:
        raise ValueError("a split key needs at least two hospitals")
    cc = make_context()
    pairs = [cc.KeyGen()]                                   # hospital 1
    for _ in range(n - 1):
        pairs.append(cc.MultipartyKeyGen(pairs[-1].publicKey))  # next hospital, from the public key so far
    channel = AESGCM.generate_key(256)
    joint = pairs[-1].publicKey
    return cc, [HospitalKey(i, n, cc, p.secretKey, joint, channel) for i, p in enumerate(pairs)]


# ---------------------------------------------------------------------------
# Files: one folder per hospital, and one for the server without any secret
# ---------------------------------------------------------------------------

def save(cc, keys, folder=KEY_DIR):
    common = {"context.bin": Serialize(cc, BINARY), "public.bin": Serialize(keys[0].public, BINARY)}
    for who in ["server"] + [f"hospital_{k.index + 1}" for k in keys]:
        d = os.path.join(folder, who)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, "used")):      # new keys, so not used yet
            os.remove(os.path.join(d, "used"))
        files = dict(common)
        if who != "server":
            k = keys[int(who.split("_")[1]) - 1]
            files |= {"share.bin": Serialize(k.share, BINARY), "channel.bin": k.channel, "n.txt": str(k.n).encode()}
        for name, blob in files.items():
            with open(os.path.join(d, name), "wb") as f:
                f.write(blob)


def _read(d, name):
    with open(os.path.join(d, name), "rb") as f:
        return f.read()


def load_server(folder=KEY_DIR):
    return enable(DeserializeCryptoContextString(_read(os.path.join(folder, "server"), "context.bin"), BINARY))


def load_hospital(hospital_id, folder=KEY_DIR):
    d = os.path.join(folder, f"hospital_{hospital_id}")
    cc = enable(DeserializeCryptoContextString(_read(d, "context.bin"), BINARY))
    return HospitalKey(hospital_id - 1, int(_read(d, "n.txt")), cc, DeserializePrivateKeyString(_read(d, "share.bin"), BINARY),
                       DeserializePublicKeyString(_read(d, "public.bin"), BINARY), _read(d, "channel.bin"))


def claim(hospital_id, folder=KEY_DIR):
    """Marks this hospital's key as used, once and for all. A second training needs a new ceremony."""
    try:
        with open(os.path.join(folder, f"hospital_{hospital_id}", "used"), "x"):
            pass
    except FileExistsError:
        raise RuntimeError("this key has already been used for a training. Make new ones: "
                           "python -m locks.split_key --hospitals N") from None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hospitals", type=int, default=4)
    a = ap.parse_args()
    save(*ceremony(a.hospitals))
    print(f"[split_key] wrote {a.hospitals} hospital folders and one server folder to {KEY_DIR}. "
          "Each hospital must receive only its own folder. In a real deployment every hospital runs its own "
          "step of the ceremony, so that nobody, including whoever runs this script, ever sees all shares.")
