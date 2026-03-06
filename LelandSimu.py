from scipy.stats import norm, gaussian_kde
import numpy as np
import matplotlib.pyplot as plt
from math import exp, sqrt, log, pi

S0 = 100
sigma = 0.25
r = 0.05
T = 1
kappa = 0.001
N = 260
dt = T / N
K = 100

def d1(S, K, r, sigma, T, t):
    return (np.log(S / K) + (r + 0.5 * sigma**2) * (T - t)) / (sigma * np.sqrt(T - t))

def d2(S, K, r, sigma, T, t):
    return d1(S, K, r, sigma, T, t) - sigma * np.sqrt(T - t)

def V_BS(S, K, r, sigma, T, t):
    if t == T:
        return max(S - K, 0)
    else:
        return S * norm.cdf(d1(S, K, r, sigma, T, t)) - K * np.exp(-r * (T - t)) * norm.cdf(d2(S, K, r, sigma, T, t))

def Delta(S, K, r, sigma, T, t):
    return norm.cdf(d1(S, K, r, sigma, T, t))

def vol_adj(sigma, kappa, dt):
    return sigma * np.sqrt(1 + (kappa / sigma) * np.sqrt(2 / (pi * dt)))

def Evolution(S0, K, r, sigma, sigma_ll, kappa, T, N, rebal_type="time", u=0.01, l=0.01):
    
    dt = T / N
    t_val = [0]
    S = [S0]
    t = 0

    # initialisation portefeuilles
    A_th, B_th, P_th, V_th = [], [], [], []
    A_ll, B_ll, P_ll, V_ll = [], [], [], []

    # Initialisation t=0
    A_th.append(Delta(S0, K, r, sigma, T, t))
    V_th.append(V_BS(S0, K, r, sigma, T, t))
    B_th.append(V_th[-1] - A_th[-1] * S0)
    P_th.append(V_th[-1])

    A_ll.append(Delta(S0, K, r, sigma_ll, T, t))
    V_ll.append(V_BS(S0, K, r, sigma_ll, T, t))
    B_ll.append(V_ll[-1] - A_ll[-1] * S0)
    P_ll.append(V_ll[-1] - kappa * np.abs(A_ll[-1]) * S0)

    # --- Boucle de simulation ---
    while t < T:
        # génération du prochain pas de temps (fixe)
        S_new = S[-1] * exp((r - 0.5 * sigma**2) * dt + sigma * sqrt(dt) * np.random.randn())
        t_new = t + dt
        if t_new > T:
            t_new = T

        # --- Rebalancement ---
        rebalance = False
        if rebal_type == "time":
            rebalance = True
        elif rebal_type == "move":
            r_move = np.log(S_new / S[-1])
            if r_move >= u or r_move <= -l:
                rebalance = True

        # --- Sans coût de transaction ---
        if rebalance:
            A_new_th = Delta(S_new, K, r, sigma, T, t_new)
        else:
            A_new_th = A_th[-1]

        P_new_th = A_th[-1] * S_new + B_th[-1] * (1 + r * dt)
        B_new_th = P_new_th - A_new_th * S_new
        V_new_th = V_BS(S_new, K, r, sigma, T, t_new)

        # --- Avec coût de transaction ---
        if rebalance:
            A_new_ll = Delta(S_new, K, r, sigma_ll, T, t_new)
        else:
            A_new_ll = A_ll[-1]

        P_new_ll = A_ll[-1] * S_new + B_ll[-1] * (1 + r * dt) - kappa * np.abs(A_new_ll - A_ll[-1]) * S_new
        B_new_ll = P_new_ll - A_new_ll * S_new
        V_new_ll = V_BS(S_new, K, r, sigma_ll, T, t_new)

        # --- Enregistrement ---
        S.append(S_new)
        t_val.append(t_new)
        A_th.append(A_new_th)
        B_th.append(B_new_th)
        P_th.append(P_new_th)
        V_th.append(V_new_th)
        A_ll.append(A_new_ll)
        B_ll.append(B_new_ll)
        P_ll.append(P_new_ll)
        V_ll.append(V_new_ll)
        t = t_new

    # --- P&L ---
    PnL_th = np.array(P_th) - np.array(V_th)
    PnL_ll = np.array(P_ll) - np.array(V_ll)

    # === Graphiques ===
    plt.figure(figsize=(10,6))
    plt.plot(t_val, P_th, label="Portefeuille sans coût")
    plt.plot(t_val, P_ll, label="Portefeuille avec coût")
    plt.plot(t_val, V_th, '--', label="Valeur option BS (théorique)")
    plt.xlabel("Temps")
    plt.ylabel("Valeur")
    plt.title(f"Évolution des portefeuilles (κ={kappa}, N={N}, type={rebal_type})")
    plt.legend()
    plt.show()

    # --- P&L evolution ---
    plt.figure(figsize=(10,6))
    plt.plot(t_val, PnL_th, label="P&L sans coût")
    plt.plot(t_val, PnL_ll, label="P&L avec coût")
    plt.title(f"Évolution du P&L (κ={kappa}, N={N}, type={rebal_type})")
    plt.xlabel("Temps")
    plt.ylabel("P&L")
    plt.legend()
    plt.show()

    # --- Histogramme + densité ---
    plt.figure(figsize=(10,6))
    plt.hist(PnL_th, bins=30, density=True, alpha=0.5, label="Sans coût")
    plt.hist(PnL_ll, bins=30, density=True, alpha=0.5, label="Avec coût")
    kde_th = gaussian_kde(PnL_th)
    kde_ll = gaussian_kde(PnL_ll)
    x_vals = np.linspace(min(PnL_th.min(), PnL_ll.min()), max(PnL_th.max(), PnL_ll.max()), 100)
    plt.plot(x_vals, kde_th(x_vals))
    plt.plot(x_vals, kde_ll(x_vals))
    plt.title(f"Densité et distribution P&L (κ={kappa}, N={N}, type={rebal_type})")
    plt.legend()
    plt.show()


# === Simulation pour les 4 cas ===
cases = [
    {"N": 260,  "kappa": 0.001},
    {"N": 1040, "kappa": 0.001},
    {"N": 260,  "kappa": 0.01},
    {"N": 1040, "kappa": 0.01},
]

for case in cases:
    dt = T / case["N"]
    sigma_ll = vol_adj(sigma, case["kappa"], dt)
    print(f"\n=== Simulation (Δt={dt:.6f}, κ={case['kappa']}, N={case['N']}) ===")

    # --- Partie II. Simulation 1 : rebalancement déterministe ---
    Evolution(S0, K, r, sigma, sigma_ll, case["kappa"], T, case["N"], rebal_type="time")

    # --- Partie II. Simulation 2 : rebalancement move-based ---
    Evolution(S0, K, r, sigma, sigma_ll, case["kappa"], T, case["N"], rebal_type="move", u=0.01, l=0.01)