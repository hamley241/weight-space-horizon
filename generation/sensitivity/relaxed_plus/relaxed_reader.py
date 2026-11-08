"""The alternative ("relaxed") reader used for the sensitivity in generation/RESULTS.md.
Identical to edits_parser.py except that '+=', '-=' and '*=' accept a list of the selected shape
(1-D list of the selected count, or 2-D list of the block's shape), applied elementwise.
Usage (repo root, repo venv): python generation/sensitivity/relaxed_plus/relaxed_reader.py <reply.md> <out.npz>"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
import edits_parser as ep
_orig = ep._apply
def _relaxed(stmt, tensors):
    m = ep._STMT.match(stmt)
    if m and m.group(3) in ('+=', '-=', '*=') and m.group(4).lstrip().startswith('['):
        name, index, op, raw = m.group(1), m.group(2), m.group(3), m.group(4)
        arr = tensors[name]; sel = ep._selection(index, arr.shape); ix = np.ix_(*sel)
        shape = tuple(len(s) for s in sel); value = ep._parse_value(raw)
        if all(not isinstance(v, list) for v in value):
            if len(value) != int(np.prod(shape)): raise ep._Bad(f"list has {len(value)} values but {int(np.prod(shape))} entries are selected")
            v = np.asarray(value, dtype=np.float32).reshape(shape)
        else:
            if len(shape) != 2 or (len(value), len(value[0])) != shape: raise ep._Bad(f"2-D list shape does not match the selected block {shape}")
            v = np.asarray(value, dtype=np.float32)
        block = arr[ix]
        arr[ix] = block + v if op == '+=' else block - v if op == '-=' else block * v
        return
    return _orig(stmt, tensors)
ep._apply = _relaxed
if __name__ == '__main__':
    res = ep.parse_reply(open(sys.argv[1]).read()); ep.to_npz(res, sys.argv[2])
    print(f"applied {res.applied}/{res.statements}, errors {len(res.errors)}")
