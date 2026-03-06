from scipy.stats import norm, gaussian_kde
import numpy as np
import matplotlib.pyplot as plt
from math import pi
import pandas as pd

S0 = 100
r = 0.05
sigma = 0.25
Nmc = 10000
t = 0
T = 1
K = 100

# Fonction support
def d1(S0, K, r, sigma, T, t):
    if T == t :
        return 0
    return (np.log(S0/K) + (r + (sigma**2) / 2) * (T - t)) / (sigma * np.sqrt(T - t))

def d2(S0, K, r, sigma, T, t):
    if T==t :
        return 0
    return (np.log(S0/K) + (r - (sigma**2) / 2) * (T - t)) / (sigma * np.sqrt(T - t))

def Call_th(S, K, r, sigma, T, t):
    if t == T:
        return max(S - K, 0)
    else:
        return S * norm.cdf(d1(S, K, r, sigma, T, t)) - K * np.exp(-r * (T - t)) * norm.cdf(d2(S, K, r, sigma, T, t))

def Delta(S, K, r, sigma, T, t):
    d1_val = d1(S, K, r, sigma, T, t)
    return norm.cdf(d1_val)

def vol_adj(sigma, kappa, dt):
    return sigma * np.sqrt(1 + (kappa / sigma) * np.sqrt(2 / (pi * dt)))

# Partie 1
def PL_Leland(K, N, T, k):
    delta = T / N
    rebal = 1
    sigma_h = sigma * np.sqrt(1 + (k / sigma) * np.sqrt(2 / (pi * delta)))
    
    A0 = Delta(S0, K, r, sigma_h, T, 0)
    V0 = Call_th(S0, K, r, sigma_h, T, 0)
    P0 = V0 - k * np.positive(A0) * S0
    B0 = V0 - A0 * S0 - k * np.positive(A0) * S0
    P0_actu = V0
    
    # Intialisation des données
    t_val = np.zeros(N)
    A = np.zeros(N)
    V = np.zeros(N)
    S = np.zeros(N)
    B = np.zeros(N)
    P = np.zeros(N)
    P_actu = np.zeros(N)
    
    # Chargement des données
    t_val[0] = t
    A[0] = A0
    B[0] = B0 
    S[0] = S0
    V[0] = V0
    P[0] = P0
    P_actu[0] = P0_actu
    
    for i in range(1,N):
        t_val[i] = t_val[i - 1] + delta
        S[i] = S[i-1] * np.exp((r - (sigma**2) / 2) * delta + sigma * np.sqrt(delta) * np.random.randn())
        
        if i % rebal == 0:  # Condition de rebalancement
            A[i] = Delta(S[i], K, r, sigma_h, T, t_val[i])
        else:
            # Pas de trading si on ne recalcul pas A (car actif risqué : action)
            A[i] = A[i-1]
        # Calcul des équations du cours
        P[i] = A[i-1] * S[i] + (1 + r * delta) * B[i-1] - k * np.positive(A[i] - A[i-1]) * S[i]
        B[i] = P[i] - A[i] * S[i]
        P_actu[i] = P[i] - (P0 - V0) * np.exp(r * t_val[i])
        V[i] = Call_th(S[i], K, r, sigma_h, T, t_val[i])
    
    return (P_actu - V, t_val)

def Leland_partie1():
    K = [80, 90, 100, 110, 120]  
    N = [260, 520, 1040, 4160, 8320]
    titre = ["K=80 et delta=1/260", "K=90 et delta=1/520", "K=100 et delta=1/1040", "K=110 et delta=1/4160", "K=120 et delta=1/8320"]
    k = 0.01
    
    for i in range(5):
       PL, t = PL_Leland(K[i], N[i], 1, k)
       plt.plot(t, PL, label=titre[i])
       
    # Plot des graphique de l'évolution du PnL avec les différentes valeurs du strike et de pas de discrétisation
    plt.legend()
    plt.title("Evolution des P&L pour différentes valeurs de K et delta")
    plt.xlabel("Temps")
    plt.ylabel("Profit et Perte")
    plt.show()

Leland_partie1()

# Partie 2
def Leland_partie2(S0, K, r, sigma, sigma_ll, kappa, T, N, rebal_type="un", u=0.01, l=0.01):
    
    dt = T / N
    t_val = [0]
    S = [S0]
    t = 0

    # INitialisation des données
    A_th = []
    B_th = []
    P_th = []
    V_th = []
    A_ll = []
    B_ll = []
    P_ll = []
    V_ll = []

    # Chargement des données
    A_th.append(Delta(S0, K, r, sigma, T, t))
    V_th.append(Call_th(S0, K, r, sigma, T, t))
    B_th.append(V_th[-1] - A_th[-1] * S0)
    P_th.append(V_th[-1])
    A_ll.append(Delta(S0, K, r, sigma_ll, T, t))
    V_ll.append(Call_th(S0, K, r, sigma_ll, T, t))
    B_ll.append(V_ll[-1] - A_ll[-1] * S0)
    P_ll.append(V_ll[-1] - kappa * np.abs(A_ll[-1]) * S0)

    while t < T:
        # génération du prochain pas de temps (fixe)
        S_new = S[-1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * np.random.randn())
        t_new = t + dt
        if t_new > T:
            t_new = T

        # Avec Rebalancement
        rebalance = False
        if rebal_type == "un":
            rebalance = True
        elif rebal_type == "deux":
            if np.log(S_new / S[-1]) >= u or np.log(S_new / S[-1]) <= -l:
                rebalance = True

        # Sans coût de transaction
        if rebalance:
            A_new_th = Delta(S_new, K, r, sigma, T, t_new)
        else:
            A_new_th = A_th[-1]

        P_new_th = A_th[-1] * S_new + B_th[-1] * (1 + r * dt)
        B_new_th = P_new_th - A_new_th * S_new
        V_new_th = Call_th(S_new, K, r, sigma, T, t_new)

        # Avec coût de transactions
        if rebalance:
            A_new_ll = Delta(S_new, K, r, sigma_ll, T, t_new)
        else:
            A_new_ll = A_ll[-1]

        P_new_ll = A_ll[-1] * S_new + B_ll[-1] * (1 + r * dt) - kappa * np.abs(A_new_ll - A_ll[-1]) * S_new
        B_new_ll = P_new_ll - A_new_ll * S_new
        V_new_ll = Call_th(S_new, K, r, sigma_ll, T, t_new)

        # Stockage des données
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

    # Calcul d'une liste contenant le PnL à chaque instant t
    PnL_th = np.array(P_th) - np.array(V_th)
    PnL_ll = np.array(P_ll) - np.array(V_ll)

    # Plot
    plt.figure(figsize=(10,6))
    plt.plot(t_val, P_th, label="Portefeuille sans coût")
    plt.plot(t_val, P_ll, label="Portefeuille avec coût")
    plt.plot(t_val, V_th, '--', label="Valeur option BS (théorique)")
    plt.xlabel("Temps")
    plt.ylabel("Valeur")
    plt.title(f"Évolution des portefeuilles (κ={kappa}, N={N}, type={rebal_type})")
    plt.legend()
    plt.show()

    # -PLot
    plt.figure(figsize=(10,6))
    plt.plot(t_val, PnL_th, label="P&L sans coût")
    plt.plot(t_val, PnL_ll, label="P&L avec coût")
    plt.title(f"Évolution du P&L (κ={kappa}, N={N}, type={rebal_type})")
    plt.xlabel("Temps")
    plt.ylabel("P&L")
    plt.legend()
    plt.show()

    # Plot de la fonction de densité et de l'histogramme des gains
    plt.figure(figsize=(10,6))
    plt.hist(PnL_th, bins=30, alpha=0.5, label="Sans coût")
    plt.hist(PnL_ll, bins=30, alpha=0.5, label="Avec coût")
    kde_th = gaussian_kde(PnL_th)
    kde_ll = gaussian_kde(PnL_ll)
    x_vals = np.linspace(min(PnL_th.min(), PnL_ll.min()), max(PnL_th.max(), PnL_ll.max()), 100)
    plt.plot(x_vals, kde_th(x_vals))
    plt.plot(x_vals, kde_ll(x_vals))
    plt.title(f"Densité et distribution P&L (κ={kappa}, N={N}, type={rebal_type})")
    plt.legend()
    plt.show()


# Simulations de chaque cas 24 graphique au total, car 4 Simulations ave 2 modes de reblacement et 3 graphiques par cas
cases = [
    {"N": 260,  "kappa": 0.001},
    {"N": 1040, "kappa": 0.001},
    {"N": 260,  "kappa": 0.01},
    {"N": 1040, "kappa": 0.01},
]

for case in cases:
    dt = T / case["N"]
    sigma_ll = vol_adj(sigma, case["kappa"], dt)

    # Partie II. Simulation 1
    Leland_partie2(S0, K, r, sigma, sigma_ll, case["kappa"], T, case["N"], rebal_type="un")

    # Partie II. Simulation 2
    Leland_partie2(S0, K, r, sigma, sigma_ll, case["kappa"], T, case["N"], rebal_type="deux", u=0.01, l=0.01)