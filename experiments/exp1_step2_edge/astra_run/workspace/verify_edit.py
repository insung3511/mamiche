"""Artifact validation and CPU weight-only quantization diagnostics."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import numpy as np
sys.path.insert(0, '/Users/bahk_insung/Documents/wsp-edge/scripts')
from weights import list_tensors, load

HERE = Path(__file__).resolve().parent
EDIT = HERE/'edit.safetensors'
with EDIT.open('rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(n))
base_shapes = {name: shape for name, _, shape in list_tensors()}
total_language = sum(math.prod(shape) for _, _, shape in list_tensors())
total_checkpoint = sum(math.prod(shape) for _, _, shape in list_tensors(prefix=''))
rows = []
for name, metadata in header.items():
    assert name.endswith('proj.weight') and len(metadata['shape']) == 2
    assert metadata['dtype'] == 'BF16'
    assert metadata['shape'] == base_shapes[name]
    a, b = load(name), load(name, path=EDIT)
    assert np.isfinite(b).all()
    rows.append({'name': name, 'shape': list(a.shape), 'stored_elements': a.size,
                 'changed_elements': int(np.count_nonzero(a != b)),
                 'relative_l2_change': float(np.linalg.norm(b-a)/np.linalg.norm(a))})
assert len(rows) == 18
permutations = json.loads((HERE/'permutations.json').read_text())
for layer, order in permutations.items():
    inverse = np.argsort(order)
    for projection in ['up', 'gate', 'down']:
        name = f'model.language_model.layers.{layer}.mlp.{projection}_proj.weight'
        original, edited = load(name), load(name, path=EDIT)
        restored = edited[:, inverse] if projection == 'down' else edited[inverse, :]
        assert np.array_equal(original, restored), name
changed = sum(r['changed_elements'] for r in rows)
stored = sum(r['stored_elements'] for r in rows)
sha = hashlib.sha256(EDIT.read_bytes()).hexdigest()
assert sha == json.loads((HERE/'selection.json').read_text())['sha256']
audit = {'sha256': sha, 'bytes': EDIT.stat().st_size, 'tensors': rows,
         'inverse_permutation_exact': True,
         'changed_elements': changed, 'stored_elements': stored,
         'language_parameter_count': total_language, 'checkpoint_parameter_count': total_checkpoint,
         'changed_language_fraction': changed/total_language,
         'changed_checkpoint_fraction': changed/total_checkpoint,
         'stored_language_fraction': stored/total_language,
         'stored_checkpoint_fraction': stored/total_checkpoint}
(HERE/'final_audit.json').write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))
