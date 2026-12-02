#!/usr/bin/env python3
"""Extract Aerial's actual BG1/Z=224 table and make independent GF(2) references.

No CUDA, no Vortex, no third-party Python dependencies in the reference.
"""
import hashlib
import json
import random
import re
import struct
import sys
from pathlib import Path

Z, KB, M, N, W = 224, 22, 46, 68, 7
SEED = 20261125


def ints(s):
    return list(map(int, re.findall(r"-?\d+", re.sub(r"/\*.*?\*/", "", s, flags=re.S))))


def load_table(path):
    text = path.read_text()
    def array(name):
        return ints(re.search(r"\b" + name + r"\[[^\]]+\]\s*=\s*\{(.*?)\};", text, re.S)[1])
    rows = array("bg1_csr_row_array")
    cols = array("bg1_csr_col_array")
    shifts = ints(re.search(r"\{\s*/\*\s*iLS = 3, Z = 224\s*\*/(.*?)\}", text, re.S)[1])
    assert len(rows) == 47 and rows[-1] == len(cols) == len(shifts) == 316
    assert all(0 <= c < N for c in cols) and all(0 <= s < Z for s in shifts)
    edges = [[(cols[i], shifts[i]) for i in range(rows[r], rows[r+1])] for r in range(M)]
    return rows, cols, shifts, edges


def references(edges, cases):
    # Solve the first 4*Z parity equations with a generic GF(2) elimination.
    # All independent inputs are solved simultaneously in separate RHS bits.
    q = 4 * Z
    aug = []
    for r in range(4):
        for t in range(Z):
            lhs = 0
            rhs = 0
            for c, s in edges[r]:
                pos = (t + s) % Z
                if c < KB:
                    for j, cb in enumerate(cases):
                        rhs ^= ((cb[c] >> pos) & 1) << j
                else:
                    assert c < KB + 4
                    lhs ^= 1 << ((c-KB)*Z + pos)
            aug.append(lhs | (rhs << q))
    for col in range(q):
        pivot = next(r for r in range(col, q) if (aug[r] >> col) & 1)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(q):
            if r != col and ((aug[r] >> col) & 1):
                aug[r] ^= aug[col]
    assert all((row & ((1 << q)-1)) == 1 << i for i, row in enumerate(aug))
    out = []
    for j, cb in enumerate(cases):
        code = list(cb) + [0] * M
        for i in range(q):
            code[KB + i//Z] |= ((aug[i] >> (q+j)) & 1) << (i % Z)
        # Remaining rows have one new parity column with an identity block.
        for r in range(4, M):
            assert (KB+r, 0) in edges[r]
            assert all(c < KB+4 or c == KB+r for c, _ in edges[r])
            for t in range(Z):
                parity = 0
                for c, s in edges[r]:
                    if c != KB+r:
                        parity ^= (code[c] >> ((t+s) % Z)) & 1
                code[KB+r] |= parity << t
        for r in range(M):
            for t in range(Z):
                assert sum((code[c] >> ((t+s) % Z)) & 1 for c, s in edges[r]) % 2 == 0
        out.append(code)
    return out


def words(cases):
    return [((col >> (32*w)) & 0xffffffff) for cb in cases for col in cb for w in range(W)]


def write_u32(path, numbers):
    path.write_bytes(struct.pack("<" + "I"*len(numbers), *numbers))


def main():
    original = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    dest.mkdir(parents=True, exist_ok=True)
    rows, cols, shifts, edges = load_table(original)
    rng = random.Random(SEED)
    mask = (1 << Z) - 1
    cases = [[0]*KB, [mask]*KB, [mask//3]*KB, [(mask//3)*2]*KB]
    for pos in (0, 31, 32, 223):
        cb = [0]*KB
        cb[pos % KB] = 1 << pos
        cases.append(cb)
    cases += [[rng.getrandbits(Z) for _ in range(KB)] for _ in range(8)]
    cases += [[rng.getrandbits(Z) for _ in range(KB-2)] + [0, 0]]
    ref = references(edges, cases)
    write_u32(dest / "table.bin", rows + cols + shifts)
    write_u32(dest / "input.bin", words(cases))
    write_u32(dest / "reference.bin", words(ref))
    manifest = dict(bg=1, Z=Z, input_bits=KB*Z, output_bits=N*Z,
                    punctured_bits=(N-2)*Z, cases=len(cases), seed=SEED,
                    table_source=str(original), sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                    verification="GF(2) elimination and full syndrome, independent of Aerial parity recurrence")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
