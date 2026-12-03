"""Write two small synthetic files in the N-CMAPSS HDF5 format (for testing the code only)."""
import os
import sys

import h5py
import numpy as np


def make(path, units_dev, units_test, rng):
    with h5py.File(path, "w") as h:
        h["W_var"] = np.array([b"alt", b"Mach", b"TRA", b"T2"])
        h["X_s_var"] = np.array([f"S{i}".encode() for i in range(14)])
        h["A_var"] = np.array([b"unit", b"cycle", b"Fc", b"hs"])
        for part, units in (("dev", units_dev), ("test", units_test)):
            W, X, A, Y = [], [], [], []
            for u in units:
                life = int(rng.integers(30, 45)); fc = int(rng.integers(1, 4))
                for c in range(1, life + 1):
                    n = int(rng.integers(40, 80)); t = np.linspace(0, 1, n)
                    alt = 30000 * np.sin(np.pi * t) * rng.uniform(.8, 1)
                    w = np.c_[alt, 0.3 + 0.5 * np.sin(np.pi * t), 60 + 20 * np.sin(np.pi * t), 500 - alt / 1000]
                    deg = (c / life) ** 2
                    x = np.c_[[w @ rng.normal(size=4) * 1e-3 + deg * (i + 1) + rng.normal(0, .1, n) for i in range(14)]].T
                    W.append(w); X.append(x); Y.append(np.full((n, 1), life - c))
                    A.append(np.c_[np.full(n, u), np.full(n, c), np.full(n, fc), np.full(n, float(c < life * 0.6))])
            h[f"W_{part}"] = np.vstack(W); h[f"X_s_{part}"] = np.vstack(X); h[f"A_{part}"] = np.vstack(A); h[f"Y_{part}"] = np.vstack(Y)


def main(out):
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(0)
    make(os.path.join(out, "N-CMAPSS_DS01-005.h5"), [1, 2, 3, 4, 5, 6], [7, 8, 9], rng)
    make(os.path.join(out, "N-CMAPSS_DS02-006.h5"), [2, 5, 10, 16, 18, 20], [11, 14, 15], rng)


if __name__ == "__main__":
    main(sys.argv[1])
