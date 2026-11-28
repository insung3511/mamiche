"""Fetch only the edited tensors from the public edited checkpoint.

Uses HTTP Range requests against the safetensors file, so we download a few MB
instead of the full 1.75 GB checkpoint. Verifies sha256 against the model card.
Saves them to data/edit_tensors.safetensors (raw bf16 kept bit-exact).
"""
import hashlib
import json
import struct
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import yaml

ROOT = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
repo = cfg["edited_model"]
fname = "model.safetensors-00001-of-00001.safetensors"
url = f"https://huggingface.co/{repo}/resolve/main/{fname}"


def get_range(start, end):
    req = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(req) as r:
        return r.read()


header_len = struct.unpack("<Q", get_range(0, 7))[0]
header = json.loads(get_range(8, 8 + header_len - 1))
base = 8 + header_len

out_header, blobs, offset = {}, [], 0
for name, want in cfg["edit"]["tensors"].items():
    meta = header[name]
    s, e = meta["data_offsets"]
    raw = get_range(base + s, base + e - 1)
    digest = hashlib.sha256(raw).hexdigest()
    ok = digest == want
    print(f"{name} {meta['dtype']} {meta['shape']} {len(raw)} bytes sha256_ok={ok}")
    if not ok:
        sys.exit(f"sha256 mismatch for {name}: {digest}")
    out_header[name] = {"dtype": meta["dtype"], "shape": meta["shape"],
                        "data_offsets": [offset, offset + len(raw)]}
    blobs.append(raw)
    offset += len(raw)

hb = json.dumps(out_header).encode()
hb += b" " * (-len(hb) % 8)
out = ROOT / "data" / "edit_tensors.safetensors"
with open(out, "wb") as f:
    f.write(struct.pack("<Q", len(hb)))
    f.write(hb)
    for b in blobs:
        f.write(b)
print("saved", out)
