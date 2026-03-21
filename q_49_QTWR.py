"""
QTWR - Quantum Time-Weighted Regression
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import random
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.utils import algorithm_globals

SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

CSV_DRAWN = "/Users/4c/Desktop/GHQ/data/loto7hh_4582_k22.csv"
CSV_ALL   = "/Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv"

MIN_VAL = [1, 2, 3, 4, 5, 6, 7]
MAX_VAL = [33, 34, 35, 36, 37, 38, 39]
NUM_QUBITS = 5
LAMBDA_REG = 0.02
DECAY_RATE = 0.003
NUM_KNOTS = 5


def load_draws():
    df = pd.read_csv(CSV_DRAWN)
    return df.values


def build_empirical(draws, pos):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    for row in draws:
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        freq[v] += 1
    return freq / freq.sum()


def build_time_weighted_empirical(draws, pos, decay=DECAY_RATE):
    n_states = 1 << NUM_QUBITS
    freq = np.zeros(n_states)
    n = len(draws)
    for t, row in enumerate(draws):
        v = int(row[pos]) - MIN_VAL[pos]
        if v >= n_states:
            v = v % n_states
        w = np.exp(-decay * (n - 1 - t))
        freq[v] += w
    if freq.sum() > 0:
        freq /= freq.sum()
    return freq


def value_to_features(v):
    theta = v * np.pi / 31.0
    return np.array([theta * (k + 1) for k in range(NUM_QUBITS)])


def compute_quantum_kernel():
    n_states = 1 << NUM_QUBITS
    fmap = ZZFeatureMap(feature_dimension=NUM_QUBITS, reps=1)

    statevectors = []
    for v in range(n_states):
        feat = value_to_features(v)
        circ = fmap.assign_parameters(feat)
        sv = Statevector.from_instruction(circ)
        statevectors.append(sv)

    K = np.zeros((n_states, n_states))
    for i in range(n_states):
        for j in range(i, n_states):
            fid = abs(statevectors[i].inner(statevectors[j])) ** 2
            K[i, j] = fid
            K[j, i] = fid

    return K


def build_knot_distributions(draws, pos, n_knots=NUM_KNOTS):
    n = len(draws)
    n_states = 1 << NUM_QUBITS
    knot_size = n // n_knots
    dists = []
    for k in range(n_knots):
        start = k * knot_size
        end = n if k == n_knots - 1 else (k + 1) * knot_size
        freq = np.zeros(n_states)
        for row in draws[start:end]:
            v = int(row[pos]) - MIN_VAL[pos]
            if v >= n_states:
                v = v % n_states
            freq[v] += 1
        if freq.sum() > 0:
            freq /= freq.sum()
        dists.append(freq)
    return np.array(dists)


def quantum_time_weighted_regression(K, y_uniform, y_weighted,
                                      knot_dists, lam=LAMBDA_REG):
    n = K.shape[0]
    n_knots = len(knot_dists)

    trend = np.zeros(n)
    if n_knots >= 2:
        for i in range(n):
            vals = [knot_dists[k][i] for k in range(n_knots)]
            x = np.arange(n_knots, dtype=float)
            x_mean = x.mean()
            y_mean = np.mean(vals)
            slope = np.sum((x - x_mean) * (vals - y_mean)) / (
                np.sum((x - x_mean) ** 2) + 1e-12)
            trend[i] = slope * (n_knots)

    X = np.hstack([
        K,
        y_weighted.reshape(-1, 1),
        trend.reshape(-1, 1)
    ])

    n_feat = X.shape[1]
    beta = np.linalg.solve(
        X.T @ X + lam * np.eye(n_feat), X.T @ y_uniform)

    pred_base = X @ beta

    alpha = 0.4
    pred = (1 - alpha) * pred_base + alpha * y_weighted

    return pred, trend


def greedy_combo(dists):
    combo = []
    used = set()
    for pos in range(7):
        ranked = sorted(enumerate(dists[pos]),
                        key=lambda x: x[1], reverse=True)
        for mv, score in ranked:
            actual = int(mv) + MIN_VAL[pos]
            if actual > MAX_VAL[pos]:
                continue
            if actual in used:
                continue
            if combo and actual <= combo[-1]:
                continue
            combo.append(actual)
            used.add(actual)
            break
    return combo


def main():
    draws = load_draws()
    print(f"Ucitano izvucenih kombinacija: {len(draws)}")

    df_all_head = pd.read_csv(CSV_ALL, nrows=3)
    print(f"Graf svih kombinacija: {CSV_ALL}")
    print(f"  Primer: {df_all_head.values[0].tolist()} ... "
          f"{df_all_head.values[-1].tolist()}")

    print(f"\n--- Kvantni kernel (ZZFeatureMap, {NUM_QUBITS}q, reps=1) ---")
    K = compute_quantum_kernel()
    print(f"  Kernel matrica: {K.shape}, rang: {np.linalg.matrix_rank(K)}")

    print(f"\n--- QTWR: decay={DECAY_RATE}, {NUM_KNOTS} vremenskih "
          f"segmenata ---")
    dists = []
    for pos in range(7):
        y_uni = build_empirical(draws, pos)
        y_tw = build_time_weighted_empirical(draws, pos)
        knots = build_knot_distributions(draws, pos)

        pred, trend = quantum_time_weighted_regression(
            K, y_uni, y_tw, knots)

        pred = pred - pred.min()
        if pred.sum() > 0:
            pred /= pred.sum()
        dists.append(pred)

        mse = np.mean((pred - y_uni) ** 2)
        trend_str = "raste" if trend.mean() > 0 else "opada"
        top_idx = np.argsort(pred)[::-1][:3]
        info = " | ".join(
            f"{i + MIN_VAL[pos]}:{pred[i]:.3f}" for i in top_idx)
        print(f"  Poz {pos+1}: MSE={mse:.6f}  trend={trend_str}  {info}")

    combo = greedy_combo(dists)

    print(f"\n{'='*50}")
    print(f"Predikcija (QTWR, deterministicki, seed={SEED}):")
    print(combo)
    print(f"{'='*50}")


if __name__ == "__main__":
    main()


"""
Ucitano izvucenih kombinacija: 4582
Graf svih kombinacija: /Users/4c/Desktop/GHQ/data/kombinacijeH_39C7.csv
  Primer: [1, 2, 3, 4, 5, 6, 7] ... [1, 2, 3, 4, 5, 6, 9]

--- Kvantni kernel (ZZFeatureMap, 5q, reps=1) ---
  Kernel matrica: (32, 32), rang: 32

--- QTWR: decay=0.003, 5 vremenskih segmenata ---
  Poz 1: MSE=0.000004  trend=opada  1:0.164 | 2:0.143 | 3:0.132
  Poz 2: MSE=0.000007  trend=opada  8:0.093 | 5:0.078 | 7:0.073
  Poz 3: MSE=0.000006  trend=raste  11:0.067 | 13:0.063 | 12:0.062
  Poz 4: MSE=0.000008  trend=raste  23:0.065 | 21:0.062 | 18:0.062
  Poz 5: MSE=0.000004  trend=raste  27:0.066 | 25:0.063 | 24:0.061
  Poz 6: MSE=0.000006  trend=opada  33:0.089 | 34:0.085 | 35:0.083
  Poz 7: MSE=0.000004  trend=raste  7:0.182 | 38:0.149 | 37:0.135

==================================================
Predikcija (QTWR, deterministicki, seed=39):
[1, 8, 11, 23, 27, 33, 38]
==================================================
"""



"""
QTWR - Quantum Time-Weighted Regression

Isti kvantni kernel (ZZFeatureMap, 5 qubita)
Gradi 3 izvora informacija: uniformnu empirijsku distribuciju, eksponencijalno tezinsku 
(novije izvlacenje = veca tezina, decay=0.003), i 5 vremenskih segmenata (knot distribucije)
Iz segmenata racuna linearni trend za svaki broj - da li njegova frekvencija raste ili opada kroz vreme
Ridge regresija na [kernel, tezinska dist, trend] features
Finalni blend: 60% regresija + 40% tezinska distribucija
Hvata i dugorocne obrasce i kratkorocne trendove
Deterministicki, brz
"""
