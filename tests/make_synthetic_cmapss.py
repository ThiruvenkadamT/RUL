"""Write small synthetic files in the C-MAPSS text format (for testing the code only)."""
import os
import sys

import numpy as np


def main(out):
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(0)
    conds6 = [(42, 0.84, 100), (10, 0.25, 100), (25, 0.62, 60), (35, 0.84, 100), (0, 0.0, 100), (20, 0.7, 100)]
    spec = dict(FD001=(1, 60, 16), FD002=(6, 30, 20), FD003=(1, 24, 16), FD004=(6, 30, 20))
    for sub, (nc, ntr, nte) in spec.items():
        conds = conds6 if nc == 6 else [conds6[4]]
        base = {c: rng.normal(0, 5, 21) + 500 for c in conds}

        def engine(L):
            rows = []
            for t in range(1, L + 1):
                c = conds[rng.integers(len(conds))]; deg = np.exp(3 * (t / L)) - 1
                s = base[c] + deg * rng.uniform(0.5, 2, 21) + rng.normal(0, 0.5, 21)
                rows.append([t, c[0] + rng.normal(0, .002), c[1] + rng.normal(0, .0002), c[2]] + list(s))
            return rows
        with open(f"{out}/train_{sub}.txt", "w") as f:
            for u in range(1, ntr + 1):
                for r in engine(rng.integers(130, 260)):
                    f.write(f"{u} " + " ".join(f"{v:.4f}" for v in r) + "\n")
        ruls = []
        with open(f"{out}/test_{sub}.txt", "w") as f:
            for u in range(1, nte + 1):
                L = rng.integers(130, 260); cut = rng.integers(15, L - 5); ruls.append(L - cut)
                for r in engine(L)[:cut]:
                    f.write(f"{u} " + " ".join(f"{v:.4f}" for v in r) + "\n")
        np.savetxt(f"{out}/RUL_{sub}.txt", np.array(ruls), fmt="%d")


if __name__ == "__main__":
    main(sys.argv[1])
