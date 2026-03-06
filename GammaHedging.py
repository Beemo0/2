from scipy.stats import norm , gaussian_kde
import numpy as np
from math import pi
import matplotlib.pyplot as plt
import pandas as pd

S0 = 1
B0 = 1
t = 0
r = 0.05
K = 1.5
sigma = 0.5
N = 100
T1 = 5
dt = T1 / N
T2 = 10
Nmc = 1000
rebal = 1

# Fonction support
def d1(S, K, r, sigma, T, t):
    return (np.log(S / K) + (r + (sigma ** 2) / 2) * (T - t)) / (sigma * np.sqrt(T - t))

def d2(S, K, r, sigma, T, t):
    return (np.log(S / K) + (r - (sigma ** 2) / 2) * (T - t)) / (sigma * np.sqrt(T - t))

def Call_th(S, K, r, sigma, T, t):
    if t == T:
        return max(S - K, 0)
    else:
        return S * norm.cdf(d1(S, K, r, sigma, T, t)) - K * np.exp(-r * (T - t)) * norm.cdf(d2(S, K, r, sigma, T, t))

def Delta(S, K, r, sigma, T, t):
    d1_val = d1(S, K, r, sigma, T, t)
    return norm.cdf(d1_val)

def Gamma(S,K,r,sigma, T,t): 
    if t == T :
        return 0
    return (np.exp(-0.5*(norm.cdf(d1(S, K, r, sigma, T, t))**2)))/(S*sigma*np.sqrt(2*pi*(T-t)))

G0 = Gamma(S0, K, r, sigma, T1, t) / Gamma(S0, K, r, sigma, T2, t)
A0 = Delta(S0, K, r, sigma, T1, t) - G0*Delta(S0, K, r, sigma, T2, t)
V0 = Call_th(S0, K, r, sigma, T1, t)
C0 = Call_th(S0, K, r, sigma, T2, t)
P0 = S0 * A0 + G0 * C0 + B0
P0_actu = V0

def SimuPortfeuille():
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
    C_val = np.zeros(N)
    G_val = np.zeros(N)
    P_actu_val = np.zeros(N)
    A_actu_val = np.zeros(N)
    PL_f = np.zeros(Nmc)
    
    # Initialisation des données
    t_val[0] = t
    S_0_val[0] = S0
    A_val[0] = A0
    B_val[0] = B0
    P_val[0] = P0
    V_val[0] = V0
    C_val[0] = C0
    G_val[0] = G0
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
    for j in range(Nmc):
        
        for i in range(1, N):
            # Incrémentation du pas de temps de t-1 à t
            t_val[i] = t_val[i - 1] + dt
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - (sigma ** 2) / 2) * dt + sigma * np.sqrt(dt) * np.random.normal())
            # Calcul de la valeur du Call selon le modèle de Black & Scholes
            C_val[i] = Call_th(S_0_val[i], K, r, sigma, T2, t_val[i])
            # Calcul du Put selon l'équation du TP
            P_val[i] = A_val[i - 1] * S_0_val[i] + G_val[i - 1] * C_val[i] + B_val[i - 1] * (1+r*dt)
            if i % rebal == 0:  # Condition de rebalancement
                # Pas de trading si on ne recalcul pas A (car actif risqué : action)
                G_val[i] = Gamma(S_0_val[i], K, r, sigma, T1, t_val[i]) / Gamma(S_0_val[i], K, r, sigma, T2, t_val[i])
                A_val[i] = Delta(S_0_val[i], K, r, sigma, T1, t_val[i]) - G_val[i]*Delta(S_0_val[i], K, r, sigma, T2, t_val[i])
            else:
                G_val[i] = G_val[i - 1]
                A_val[i] = A_val[i - 1]
            # Calcul des équations du cours
            B_val[i] = P_val[i] - A_val[i] * S_0_val[i] - G_val[i] * C_val[i]
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
            V_val[i] = Call_th(S_0_val[i], K, r, sigma, T1, t_val[i])
            
        
        # Calcul d'une liste contenant le PnL à chaque instant t
        PL_f[j] = P_actu_val[-1] - V_val[-1]
           
    plt.plot(t_val, P_actu_val-V_val)
    plt.xlabel("T")
    plt.ylabel("V")
    plt.title("Erreur entre l'option et du portefeuille de couverture actualisé")
    plt.show()
    
    # Calcul de la fonction de Repartition        
    a = 0.5
    x=np.zeros(N)
    repartition=np.zeros(N)
    densite=np.zeros(N)
    for i in range(N):
        x[i]=-a+(2*a)/(N) * (i-1)
        compteur=0
        for n in range(Nmc):
            if PL_f[n] <= x[i]:
                compteur=compteur+1
            repartition[i]=compteur/Nmc
    # Calcul de la fonction de Densité        
    for j in range(N-1):
        densite[j]=repartition[j+1]-repartition[j]
    fig = plt.figure()
    plt.plot(x,repartition)
    plt.xlim([-0.3,0.3])
    plt.title("Fonction de répartition du P&L")
    plt.show()
    plt.plot(x,densite)
    plt.xlim([-0.3,0.3])
    plt.title("Fonction de densité du P&L")
    plt.show()
    
SimuPortfeuille()