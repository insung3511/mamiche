"""Weight-only closed-form experiments; all model calls go through forward.py."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import struct
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, '/Users/bahk_insung/Documents/wsp-edge/scripts')
from weights import list_tensors, load, save_edit

PYTHON = '/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python'
FORWARD = '/Users/bahk_insung/Documents/wsp-edge/scripts/forward.py'
NAMES = [n for n, _, shape in list_tensors() if len(shape) == 2 and n.endswith('proj.weight')]


class LazyEdits:
    """Supply tensors on demand to save_edit, avoiding a second model in RAM."""
    def __init__(self, iterator):
        self.iterator = iterator

    def items(self):
        return self.iterator()


def save_streamed(tensors, path):
    """Use official save_edit on full tensors; stream their bf16 bytes together.

    Avoid save_edit's multi-gigabyte final concatenation on this disk-limited host.
    """
    path = Path(path)
    temporary = path.with_suffix('.tensor.tmp')
    partial = path.with_suffix('.partial')
    reserve = 65536
    header, offset = {}, 0
    try:
        with partial.open('wb') as output:
            output.write(struct.pack('<Q', reserve) + b' '*reserve)
            for name, value in tensors.items():
                save_edit({name: value}, temporary)
                with temporary.open('rb') as source:
                    length = struct.unpack('<Q', source.read(8))[0]
                    metadata = json.loads(source.read(length))[name]
                    size = metadata['data_offsets'][1]
                    metadata['data_offsets'] = [offset, offset+size]
                    header[name] = metadata
                    offset += size
                    shutil.copyfileobj(source, output, length=1024*1024)
            encoded = json.dumps(header).encode()
            assert len(encoded) <= reserve
            output.seek(8)
            output.write(encoded + b' '*(reserve-len(encoded)))
        partial.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def bf16(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def quant(x):
    lo = x.min(axis=-1, keepdims=True)
    hi = x.max(axis=-1, keepdims=True)
    s = np.maximum((hi - lo) / 15, 1e-20)
    return np.clip(np.rint((x - lo) / s), 0, 15) * s + lo


def endpoints(x, mode, shrink=0.96, importance=None):
    """Enumerate grids; fixed-code affine fits use only 2x2 normal equations."""
    lo = x.min(-1, keepdims=True)
    hi = x.max(-1, keepdims=True)
    best = x.copy()
    weight = 1 if importance is None else importance
    best_loss = (weight*np.square(quant(x) - x)).sum(-1)
    fractions = [shrink] if mode == 'clip' else [0.90, 0.94, 0.98, 1.0, 1.02]
    for fraction in fractions:
        center = (lo + hi) / 2
        b = center + (lo - center) * fraction
        s = np.maximum((hi-lo) * fraction / 15, 1e-20)
        for step in range(1 if mode == 'clip' else 3):
            code = np.clip(np.rint((x-b)/s), 0, 15)
            if mode != 'clip':
                if importance is None:
                    cm = code.mean(-1, keepdims=True)
                    xm = x.mean(-1, keepdims=True)
                else:
                    cm = (weight*code).sum(-1,keepdims=True)/weight.sum(-1,keepdims=True)
                    xm = (weight*x).sum(-1,keepdims=True)/weight.sum(-1,keepdims=True)
                cc = code - cm
                s = np.maximum((weight*cc * (x-xm)).sum(-1, keepdims=True) /
                               np.maximum((weight*cc*cc).sum(-1, keepdims=True), 1e-20), 1e-20)
                b = xm-s*cm
            left, right = bf16(b), bf16(b+15*s)
            # Only alter the extremes; other weights retain their original values.
            candidate = np.clip(x, left, right)
            amin, amax = x.argmin(-1), x.argmax(-1)
            np.put_along_axis(candidate, amin[:, None], left, -1)
            np.put_along_axis(candidate, amax[:, None], right, -1)
            loss = (weight*np.square(quant(candidate)-x)).sum(-1)
            better = loss < best_loss
            best[better] = candidate[better]
            best_loss[better] = loss[better]
            # Next fit starts from the actual representable endpoints.
            b, s = left, np.maximum((right-left)/15, 1e-20)
    return best


def build(path, mode, shrink=0.96, include='all'):
    stats = []
    start = time.time()
    def iterator():
        for index, name in enumerate(NAMES):
            if include != 'all' and include not in name:
                continue
            w = load(name)
            x = w.reshape(-1, 64)
            y = np.empty_like(x)
            for i in range(0, len(x), 8192):
                y[i:i+8192] = endpoints(x[i:i+8192], mode, shrink)
            y = bf16(y)
            mse_before = float(np.square(quant(x)-x).sum(dtype=np.float64))
            mse_after = float(np.square(quant(y)-x).sum(dtype=np.float64))
            stats.append(dict(name=name, size=w.size, changed=int(np.count_nonzero(y != x)),
                              sse_before=mse_before, sse_after=mse_after))
            print(json.dumps(dict(index=index, name=name, error_ratio=mse_after/mse_before,
                                  elapsed=time.time()-start)), flush=True)
            yield name, y.reshape(w.shape)
    save_streamed(LazyEdits(iterator), path)
    Path(str(path)+'.json').write_text(json.dumps(dict(mode=mode, shrink=shrink, include=include,
                                                    tensors=stats), indent=2))


def evaluate(label, path=None, bits=4, prompt=None):
    command = [PYTHON, FORWARD, '--bits', str(bits)]
    command += ['--fidelity'] if prompt is None else ['--no-think', '--max-tokens', '2048', '--prompt', prompt]
    if path:
        command += ['--weights', str(Path(path).resolve())]
    record = dict(label=label, command=command, started=time.time(), kind='fidelity' if prompt is None else 'generation')
    if path:
        with open(path,'rb') as f:
            record['sha256'] = hashlib.file_digest(f,'sha256').hexdigest()
        metadata_path = Path(str(path)+'.json')
        if metadata_path.exists():
            record['recipe'] = {k:v for k,v in json.loads(metadata_path.read_text()).items()
                                if k not in ('details','tensors')}
    with (ROOT/'calls.jsonl').open('a') as f:
        f.write(json.dumps(dict(event='start', **record))+'\n')
    p = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    record.update(stdout=p.stdout, stderr=p.stderr, returncode=p.returncode, seconds=time.time()-record['started'])
    if p.returncode == 0 and prompt is None:
        record['metrics'] = json.loads(p.stdout)
    with (ROOT/'calls.jsonl').open('a') as f:
        f.write(json.dumps(dict(event='finish', **record))+'\n')
    print(json.dumps(record), flush=True)
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['build', 'eval'])
    p.add_argument('--mode', default='fit', choices=['fit', 'clip'])
    p.add_argument('--shrink', type=float, default=0.96)
    p.add_argument('--include', default='all')
    p.add_argument('--path')
    p.add_argument('--label', default='experiment')
    p.add_argument('--bits', type=int, default=4)
    a = p.parse_args()
    if a.action == 'build':
        build(a.path, a.mode, a.shrink, a.include)
    else:
        evaluate(a.label, a.path, a.bits)
