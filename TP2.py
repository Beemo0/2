from scipy.stats import norm , gaussian_kde, probplot
import numpy as np
import matplotlib.pyplot as plt
from math import *
import pandas as pd

# Paramètres
S0 = 1
B0 = 1
t = 0
T = 5
r = 0.05
K = 1.5
sigma = 0.5
N = 100
dt = T / N
Nmc = 1000
rebal = 1
alpha = 0.1

# Fonction de support
def d1(S, K, r, sigma, T, t):
    return (np.log(S / K) + (r + 0.5 * sigma**2) * (T - t)) / (sigma * np.sqrt(T - t))

def d2(S, K, r, sigma, T, t):
    return (np.log(S / K) + (r - 0.5 * sigma**2) * (T - t)) / (sigma * np.sqrt(T - t))


def Call_th(S, K, r, sigma, T, t):
    if T == t:
        return max(S - K, 0)
    else:
        return S * norm.cdf(d1(S, K, r, sigma, T, t)) - K * np.exp(-r * (T - t)) * norm.cdf(d2(S, K, r, sigma, T, t))
    
def Delta(S, K, r, sigma, T, t):
    return norm.cdf(d1(S, K, r, sigma, T, t))

A0 = Delta(S0, K, r, sigma, T, t)
V0 = Call_th(S0, K, r, sigma, T, t)
P0 = A0 * S0 + B0
P0_actu = V0

def SimuPortfeuille(S0,r,K,T,N,sigma,rebal):
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
    P_actu_val = np.zeros(N)
    A_actu_val = np.zeros(N)
    PL_f = np.zeros(Nmc)
    
    # Chargement des données
    t_val[0] = t
    S_0_val[0] = S0
    A_val[0] = A0
    B_val[0] = B0
    P_val[0] = P0
    V_val[0] = V0
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
    for j in range(Nmc):
        
        for i in range(1, N):
            t_val[i] = t_val[i - 1] + dt
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * np.random.normal())
            if i % rebal == 0:  # Condition de rebalancement
                A_val[i] = Delta(S_0_val[i], K, r, sigma, T, t_val[i])
            else:
                A_val[i] = A_val[i - 1]
            # Calcul des équation du cours
            P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            V_val[i] = Call_th(S_0_val[i], K, r, sigma, T, t_val[i])
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
            A_actu_val[i] = A_val[i] - A_val[i-1]
        
        # Calcul d'une liste contenant le PnL à chaque instant t
        PL_f[j] = P_actu_val[-1] - V_val[-1]
    moyenne = np.mean(PL_f)
    variance = np.var(PL_f)
    print("Moyenne arithmétique de Profit and Loss :",moyenne)
    print("Variance de Profit and Loss :",variance)


    plt.plot(t_val, V_val, label="Call")
    plt.plot(t_val, P_actu_val, label="Portefeuille")
    plt.xlabel("T")
    plt.ylabel("V")
    plt.title("Évolution de l'option et du portefeuille de couverture actualisé")
    plt.show()
    
    plt.plot(t_val,A_val)
    plt.plot(t_val,B_val)
    plt.xlabel("t")
    plt.ylabel("A et B")
    plt.title("Auto-financement, relation action-cash")
    plt.show()
    
    plt.plot(t_val, A_actu_val)
    plt.xlabel("t")
    plt.ylabel("A actu")
    plt.title("P&L")
    plt.show()

    # Fonction de Repartition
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
    # Fonction de Densité        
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

#SimuPortfeuille(S0,r,K,T,N,sigma,rebal)

def SimulationNmc():
    St_val = np.zeros((Nmc, N + 1))  
    
    for j in range(Nmc):
        S_0_val = np.zeros(N + 1)
        S_0_val[0] = S0 
        
        for i in range(1, N + 1):
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * np.random.normal())
        St_val[j, :] = S_0_val  
    
    
    plt.figure(figsize=(10, 6))
    t = np.linspace(0, T, N + 1)
    for j in range(Nmc):
        plt.plot(t, St_val[j, :])  
    plt.title("1000 simulations de l'évolution du prix d'une action")
    plt.xlabel("Temps")
    plt.ylabel("Prix de l'action")
    plt.show()
    
    # Calcul de la moyenne et de la variance du prix de l'action
    print("Moyenne empirique :", np.mean(St_val))
    print("Moyenne théorique : S0.exp(rT) = 1.284")
    
    print("Variance empirique :", np.var(St_val))

#SimulationNmc()

def SimuPortfeuille_Evol(S0,r,K,T,N,sigma,rebal):
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
    P_actu_val = np.zeros(N)
    A_actu_val = np.zeros(N)
    PL_f = np.zeros(Nmc)
    
    # Chargement des données
    t_val[0] = t
    S_0_val[0] = S0
    A_val[0] = A0
    B_val[0] = B0
    P_val[0] = P0
    V_val[0] = V0
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
    for j in range(Nmc):
        
        for i in range(1, N):
            t_val[i] = t_val[i - 1] + dt
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - (sigma ** 2) / 2) * dt + sigma * np.sqrt(dt) * np.random.normal())
            if i % rebal == 0:  # Condition de rebalancement
                A_val[i] = Delta(S_0_val[i], K, r, sigma, T, t_val[i])
            else:
                A_val[i] = A_val[i - 1]
            # Calcul des équation du cours
            P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            V_val[i] = Call_th(S_0_val[i], K, r, sigma, T, t_val[i])
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
            A_actu_val[i] = A_val[i] - A_val[i-1]
        
        # Calcul d'une liste contenant le PnL à chaque instant t
        PL_f[j] = P_actu_val[-1] - V_val[-1]
    
    # Application des conditions de rebalancement sur l'évolution du PnL
    if rebal == 1 :
        plt.plot(t_val,A_val, label = "Rebalancement pour t")
    if rebal == 2 :
        plt.plot(t_val,A_val, label = "Rebalancement 1 fois sur 2")
    if rebal == 5 :
        plt.plot(t_val,A_val, label = "Rebalancement 1 fois sur 5")
    if rebal == 20 :
        plt.plot(t_val,A_val, label = "Rebalancement 1 fois sur 20")
    if rebal == 25 :
        plt.plot(t_val,A_val, label = "Rebalancement 1 fois sur 25")
    if rebal == 50 :
        plt.plot(t_val,A_val, label = "Rebalancement 1 fois sur 50")
    if rebal == 100 :
        plt.plot(t_val,A_val, label = "Rebalancement 1 fois sur 100 (aucun)")

def SimuPortfeuille_Rep(S0,r,K,T,N,sigma,rebal):
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
    P_actu_val = np.zeros(N)
    A_actu_val = np.zeros(N)
    PL_f = np.zeros(Nmc)
    
    # Chagement des données
    t_val[0] = t
    S_0_val[0] = S0
    A_val[0] = A0
    B_val[0] = B0
    P_val[0] = P0
    V_val[0] = V0
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
    for j in range(Nmc):
        
        for i in range(1, N):
            t_val[i] = t_val[i - 1] + dt
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - (sigma ** 2) / 2) * dt + sigma * np.sqrt(dt) * np.random.normal())
            if i % rebal == 0:  # Condition de rebalancement
                A_val[i] = Delta(S_0_val[i], K, r, sigma, T, t_val[i])
            else:
                A_val[i] = A_val[i - 1]
            # Calcul des équation du cours
            P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            V_val[i] = Call_th(S_0_val[i], K, r, sigma, T, t_val[i])
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
            A_actu_val[i] = A_val[i] - A_val[i-1]
        
        # Calcul d'une liste contenant le PnL à chaque instant t
        PL_f[j] = P_actu_val[-1] - V_val[-1]
    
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

    # Application des conditions de rebalancement du la fonction de répartition       
    if rebal == 1 :
        plt.plot(x,repartition, label="Rebalancement à chaque t")
    if rebal == 2:
        plt.plot(x,repartition, label="Rebalancement 1 fois sur 2")
    if rebal == 5:
        plt.plot(x,repartition, label="Rebalancement 1 fois sur 5")   
    if rebal == 20:
        plt.plot(x,repartition, label="Rebalancement 1 fois sur 20")
    if rebal == 25:
        plt.plot(x,repartition, label="Rebalancement 1 fois sur 25")
    if rebal == 50:
        plt.plot(x,repartition, label="Rebalancement 1 fois sur 50")
    if rebal == 100:
        plt.plot(x,repartition, label="Aucun rebalancement")  

def SimuPortfeuille_Den(S0,r,K,T,N,sigma,rebal):
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
    P_actu_val = np.zeros(N)
    A_actu_val = np.zeros(N)
    PL_f = np.zeros(Nmc)
    
    # Chargement des données
    t_val[0] = t
    S_0_val[0] = S0
    A_val[0] = A0
    B_val[0] = B0
    P_val[0] = P0
    V_val[0] = V0
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
    for j in range(Nmc):
        
        for i in range(1, N):
            t_val[i] = t_val[i - 1] + dt
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - (sigma ** 2) / 2) * dt + sigma * np.sqrt(dt) * np.random.normal())
            if i % rebal == 0:  # Condition de rebalancement
                A_val[i] = Delta(S_0_val[i], K, r, sigma, T, t_val[i])
            else:
                A_val[i] = A_val[i - 1]
            # Calcul des équation du cours
            P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            V_val[i] = Call_th(S_0_val[i], K, r, sigma, T, t_val[i])
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
            A_actu_val[i] = A_val[i] - A_val[i-1]
        
        # Calcul d'une liste contenant le PnL à chaque instant t
        PL_f[j] = P_actu_val[-1] - V_val[-1]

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
    # On utilise la fonction de répartition pour avoir la fonction de Densité        
    for j in range(N-1):
        densite[j]=repartition[j+1]-repartition[j]
    
    for j in range(N-1):
        densite[j]=repartition[j+1]-repartition[j]
    
    # Application des conditions de rebalancement du la fonction de répartition          
    if rebal == 1 :
        plt.plot(x,densite, label="Rebalancement à chaque t")
    if rebal == 2:
        plt.plot(x,densite, label="Rebalancement 1 fois sur 2")
    if rebal == 5:
        plt.plot(x,densite, label="Rebalancement 1 fois sur 5")
    if rebal == 20:
        plt.plot(x,densite, label="Rebalancement 1 fois sur 20")  
    if rebal == 25:
        plt.plot(x,densite, label="Rebalancement 1 fois sur 25")
    if rebal == 50:
        plt.plot(x,densite, label="Rebalancement 1 fois sur 50")
    if rebal == 100:
        plt.plot(x,densite, label="Aucune couverture")


def Rebalancement():
    rebalancements = [100,50,25,20,5,2,1]
    plt.figure()
    
    # Plot de l'évolution du PnL avec les différentes conditions de rebalancement
    for rebal in rebalancements:
        SimuPortfeuille_Evol(S0,r,K,T,N,sigma,rebal)
    plt.title("Rebalancement")
    plt.xlabel("Temps")
    plt.ylabel("Valeur du portefeuille")
    plt.legend()
    plt.show()

    # Plot de l'évolution de la fonction de répartition avec les différentes conditions de rebalancement
    for rebal in rebalancements:
        SimuPortfeuille_Rep(S0,r,K,T,N,sigma,rebal)
    plt.title("Répartition des rebalancements")
    plt.xlabel("Temps")
    plt.ylabel("Valeur du portefeuille")
    plt.legend()
    plt.show()
    
    # Plot de l'évolution de la fonction de densité avec les différentes conditions de rebalancement
    for rebal in rebalancements:
        SimuPortfeuille_Den(S0,r,K,T,N,sigma,rebal)
    plt.title("Densité des rebalancements")
    plt.xlabel("Temps")
    plt.ylabel("Valeur du portefeuille")
    plt.legend()
    plt.show()

#Rebalancement()


def PourVaR(S0,r,K,T,N,sigma,rebal,Nmc):
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
    P_actu_val = np.zeros(N)
    A_actu_val = np.zeros(N)
    PL_f = np.zeros(Nmc)
    
    # Chargement des données
    t_val[0] = t
    S_0_val[0] = S0
    A_val[0] = A0
    B_val[0] = B0
    P_val[0] = P0
    V_val[0] = V0
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
    for j in range(Nmc):
        
        for i in range(1, N):
            t_val[i] = t_val[i - 1] + dt
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - (sigma ** 2) / 2) * dt + sigma * np.sqrt(dt) * np.random.normal())
            if i % rebal == 0:  # Condition de rebalancement
                A_val[i] = Delta(S_0_val[i], K, r, sigma, T, t_val[i])
            else:
                A_val[i] = A_val[i - 1]
            # Calcul des équations du cours
            P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            V_val[i] = Call_th(S_0_val[i], K, r, sigma, T, t_val[i])
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
            A_actu_val[i] = A_val[i] - A_val[i-1]
        
        # Calcul d'une liste contenant le PnL à chaque instant t
        PL_f[j] = P_actu_val[-1] - V_val[-1]
        
        
    return PL_f 

# Calcul de la VaR
def VaR(PL, alpha):
    # Trie la liste des PnL dans l'ordre
    sorted_PL = np.sort(PL)
    # Partie entière de alpha * la longueur ie Nmc
    index = int(alpha * len(sorted_PL))
    return sorted_PL[index]

def FreqVaR(S0, r, K, T, N, sigma, Nmc):
    rebal_frequencies = [1, 10]
    results = {}
  
    # Application des rebalancement sur la VaR pour voir son effet
    for rebal in rebal_frequencies:
        PL = PourVaR(S0, r, K, T, N, sigma, rebal, Nmc)
        var_10_percent = VaR(PL, 0.1)
        results[rebal] = (PL, var_10_percent)
        print(f"Rebalancement {rebal} - VaR à 10% : {var_10_percent}")

    plt.figure(figsize=(12, 6))

    # Calcul de la fonction de Densité 
    plt.subplot(1, 2, 1)
    for rebal in rebal_frequencies:
        PL, _ = results[rebal]
        kde = gaussian_kde(PL)  
        x = np.linspace(min(PL), max(PL), 1000)  
        plt.plot(x, kde(x), label=f'Rebalancement {rebal}')
    plt.title("Densité empirique du P&L")
    plt.xlabel("P&L")
    plt.xlim(-0.5, 0.5)
    plt.ylabel("Densité")
    plt.legend()

    #  Calcul de la fonction de Répartition 
    plt.subplot(1, 2, 2)
    for rebal in rebal_frequencies:
        PL, var_10_percent = results[rebal]
        sorted_PL = np.sort(PL)
        cdf = np.arange(1, Nmc + 1) / Nmc
        plt.step(sorted_PL, cdf, where='post', label=f'Rebalancement {rebal}')
        plt.scatter([var_10_percent], [0.1], color='red', label=f'VaR à 10% (Rebal {rebal})', zorder=5)

    plt.title("Fonction de répartition empirique du P&L")
    plt.xlabel("P&L")
    plt.ylabel("F(x)")
    plt.xlim(-0.5, 0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Plot de la figure Quantile - Quantile du Pnl
    plt.figure(figsize=(8, 6))
    for rebal in rebal_frequencies:
        PL, _ = results[rebal]
        probplot(PL, dist="norm", plot=plt)
        plt.title(f"Q-Q plot du P&L (Rebalancement {rebal})")
        plt.xlabel("Quantiles théoriques normaux")
        plt.ylabel("Quantiles empiriques P&L")
        plt.grid(True)
        plt.show()

    return results

#FreqVaR(S0, r, K, T, N, sigma, Nmc)

def volatilite(sigma_vol, model):
    if model == 1:
        if np.random.rand() < 0.88:
            return 0.5
        else :
            return 0.3
            
    elif model == 2:
        if sigma_vol == 0.3 and np.random.rand() < 0.05:
            return 0.5
        if sigma_vol == 0.5 and np.random.rand() < 0.05:
            return 0.3
        return sigma_vol
    

def SimuPortfeuilleVol(S0,r,K,T,N,sigma,rebal,model):
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
    P_actu_val = np.zeros(N)
    A_actu_val = np.zeros(N)
    sigma_vol_val = np.zeros(N)  
    Nmc = 1000

    # Initialisation des valeurs au temps initial
    t_val[0] = t
    S_0_val[0] = S0
    A_val[0] = A0
    B_val[0] = B0
    P_val[0] = P0
    V_val[0] = V0
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    sigma_vol_val[0] = sigma

    PL_f = np.zeros(Nmc)

    # Stockage du PnL pour le graphique
    PL_temps = np.zeros(N)  
    
    for j in range(Nmc):
        sigma_vol = sigma
        for i in range(1, N):
            t_val[i] = t_val[i - 1] + dt
            sigma_vol = volatilite(sigma_vol, model)
            sigma_vol_val[i] = sigma_vol
            S_0_val[i] = S_0_val[i - 1] * np.exp(((sigma_vol_val[i]**2 - r)/2) * dt + sigma_vol_val[i] * np.sqrt(dt) * np.random.normal())
            if i % rebal == 0:
                A_val[i] = Delta(S_0_val[i], K, r, sigma_vol_val[i], T, t_val[i])
            else:
                # Pas de trading si on ne recalcul pas A (car actif risqué : action)
                A_val[i] = A_val[i - 1]
            P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            V_val[i] = Call_th(S_0_val[i], K, r, sigma_vol_val[i], T, t_val[i])
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])

        PL_f[j] = P_actu_val[-1] - V_val[-1]

        if j == 0:
            PL_temps = P_actu_val - V_val

    # Tracer l'évolution du PnL dans le temps
    plt.plot(t_val, PL_temps, label="PnL")
    plt.xlabel("Temps")
    plt.ylabel("PnL")
    plt.legend()
    plt.title("Évolution du PnL sur une simulation")
    plt.show()

    # Affichage de la volatilité au cours du temps
    plt.plot(t_val, sigma_vol_val)
    plt.xlabel("Temps")
    plt.ylabel("Volatilité")
    plt.title("Évolution de la volatilité")
    plt.show()

    # Calcul de la fonction de Répartition
    a = 0.5
    x = np.zeros(N)
    repartition = np.zeros(N)
    densite = np.zeros(N)
    for i in range(N):
        x[i] = -a + (2 * a) / N * (i - 1)
        compteur = 0
        for n in range(Nmc):
            if PL_f[n] <= x[i]:
                compteur = compteur + 1
            repartition[i] = compteur / Nmc
    # Calcul de la fonction de Densité        
    for j in range(N - 1):
        densite[j] = repartition[j + 1] - repartition[j]
    fig = plt.figure()
    plt.plot(x, repartition)
    plt.xlim([-0.6, 0.6])
    plt.title("Fonction de répartition du P&L")
    plt.show()
    plt.plot(x, densite)
    plt.xlim([-0.6, 0.6])
    plt.title("Fonction de densité du P&L")
    plt.show()
    
#SimuPortfeuilleVol(S0,r,K,T,N,0.5,rebal,1) #joli avg
#SimuPortfeuilleVol(S0,r,K,T,N,0.3,rebal,2) #weird pnl trop sharp "

#ok model 2 avec sigma = 0.3 et proba 0.05

def SimuPortfeuille7a(S0,r,K,T,N,sigma,rebal):
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
    P_actu_val = np.zeros(N)
    A_actu_val = np.zeros(N)
    PL_f = np.zeros(Nmc)
    
    # Intialisation des données
    t_val[0] = t
    S_0_val[0] = S0
    A_val[0] = A0
    B_val[0] = B0
    P_val[0] = P0
    V_val[0] = V0
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
    for j in range(Nmc):
        
        for i in range(1, N):
            t_val[i] = t_val[i - 1] + dt
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - (0.3 ** 2) / 2) * dt + 0.3 * np.sqrt(dt) * np.random.normal())
            if i % rebal == 0:  # Condition de rebalancement
                A_val[i] = Delta(S_0_val[i], K, r, sigma, T, t_val[i])
            else:
                # Pas de trading si on ne recalcul pas A (car actif risqué : action)
                A_val[i] = A_val[i - 1]
            # Calcul des équations du cours
            P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            V_val[i] = Call_th(S_0_val[i], K, r, sigma, T, t_val[i])
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
            A_actu_val[i] = A_val[i] - A_val[i-1]
        
        # Calcul d'une liste contenant le PnL à chaque instant t
        PL_f[j] = P_actu_val[-1] - V_val[-1]
    
           
    plt.plot(t_val, V_val, label="Call")
    plt.plot(t_val, P_actu_val, label="Portefeuille")
    plt.xlabel("T")
    plt.ylabel("V")
    plt.title("Couverture pour sigma_imp=0.5 et sigma_hist = 0.3")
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
    plt.xlim([-0.6,0.6])
    plt.title("Fonction de répartition du P&L pour sigma_imp=0.5 et sigma_hist=0.3")
    plt.show()
    plt.plot(x,densite)
    plt.xlim([-0.6,0.6])
    plt.title("Fonction de densité du P&L pour sigma_imp=0.5 et sigma_hist=0.3")
    plt.show()

#SimuPortfeuille7a(S0,r,K,T,N,0.5,rebal)

def SimuPortfeuille7b(S0,r,K,T,N,sigma,rebal):
    sigma = 0.3
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
    P_actu_val = np.zeros(N)
    A_actu_val = np.zeros(N)
    PL_f = np.zeros(Nmc)

    # Intialisation des données   
    t_val[0] = t
    S_0_val[0] = S0
    A_val[0] = A0
    B_val[0] = B0
    P_val[0] = P0
    V_val[0] = V0
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
    for j in range(Nmc):
        
        for i in range(1, N):
            t_val[i] = t_val[i - 1] + dt
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - (0.5 ** 2) / 2) * dt + 0.5 * np.sqrt(dt) * np.random.normal())
            if i % rebal == 0:  # Condition de rebalancement
                A_val[i] = Delta(S_0_val[i], K, r, sigma, T, t_val[i])
            else:
                # Pas de trading si on ne recalcul pas A (car actif risqué : action)
                A_val[i] = A_val[i - 1]
            # Calcul des équations du cours
            P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            V_val[i] = Call_th(S_0_val[i], K, r, sigma, T, t_val[i])
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
            A_actu_val[i] = A_val[i] - A_val[i-1]
        
        # Calcul d'une liste contenant le PnL à chaque instant t
        PL_f[j] = P_actu_val[-1] - V_val[-1]
    
           
    plt.plot(t_val, V_val, label="Call")
    plt.plot(t_val, P_actu_val, label="Portefeuille")
    plt.xlabel("T")
    plt.ylabel("V")
    plt.title("Couverture pour sigma_imp=0.3 et sigma_hist = 0.5")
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
    plt.xlim([-0.6,0.6])
    plt.title("Fonction de répartition du P&L pour sigma_imp=0.3 et sigma_hist = 0.5")
    plt.show()
    plt.plot(x,densite)
    plt.xlim([-0.6,0.6])
    plt.title("Fonction de densité du P&L pour sigma_imp=0.3 et sigma_hist = 0.5")
    plt.show()

#SimuPortfeuille7b(S0,r,K,T,N,0.3,rebal)

def volatilite7c(sigma, model):
    if model == 1:
        return 0.3 if np.random.rand() <= 0.5 else 0.5
    
    elif model == 2:
        if sigma == 0.3 and np.random.rand() < 0.05:
            return 0.5
        if sigma == 0.5 and np.random.rand() < 0.05:
            return 0.3
        return sigma 

def SimuPortfeuille7c(S0,r,K,T,N,sigma,rebal,model):
    sigma = 0.4
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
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
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
    for j in range(Nmc):
        
        for i in range(1, N):
            t_val[i] = t_val[i - 1] + dt
            vol_h = volatilite7c(sigma,model)
            S_0_val[i] = S_0_val[i - 1] * np.exp((r - (vol_h ** 2) / 2) * dt + vol_h * np.sqrt(dt) * np.random.normal())
            if i % rebal == 0:  # Condition de rebalancement
                A_val[i] = Delta(S_0_val[i], K, r, sigma, T, t_val[i])
            else:
                # Pas de trading si on ne recalcul pas A (car actif risqué : action)
                A_val[i] = A_val[i - 1]
            # Calcul des équations du cours
            P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
            V_val[i] = Call_th(S_0_val[i], K, r, sigma, T, t_val[i])
            P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
            A_actu_val[i] = A_val[i] - A_val[i-1]
        
        # Calcul d'une liste contenant le PnL à chaque instant t
        PL_f[j] = P_actu_val[-1] - V_val[-1]
    
           
    plt.plot(t_val, V_val, label="Call")
    plt.plot(t_val, P_actu_val, label="Portefeuille")
    plt.xlabel("T")
    plt.ylabel("V")
    plt.title("Couverture pour sigma_imp=0.4")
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
    plt.xlim([-0.6,0.6])
    plt.title("Fonction de répartition du P&L")
    plt.show()
    plt.plot(x,densite)
    plt.xlim([-0.4,0.4])
    plt.title("Fonction de densité du P&L")
    plt.show()

#SimuPortfeuille7c(S0,r,K,T,N,sigma,rebal,1)
#SimuPortfeuille7c(S0,r,K,T,N,sigma,rebal,2)


#PARTIE 2
B0 = V0 - A0*S0
P0 = V0

def SimuCash(S0,r,K,T,N,sigma,rebal):
    t_val = np.zeros(N)
    S_0_val = np.zeros(N)
    A_val = np.zeros(N)
    P_val = np.zeros(N)
    B_val = np.zeros(N)
    V_val = np.zeros(N)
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
    P_actu_val[0] = P0_actu
    A_actu_val[0] = 0
    
        
    for i in range(1, N):
        t_val[i] = t_val[i - 1] + dt
        S_0_val[i] = S_0_val[i - 1] * np.exp((r - (sigma ** 2) / 2) * dt + sigma * np.sqrt(dt) * np.random.normal())
        if i % rebal == 0:  # Condition de rebalancement
            A_val[i] = Delta(S_0_val[i], K, r, sigma, T, t_val[i])
        else:
            # Pas de trading si on ne recalcul pas A (car actif risqué : action)
            A_val[i] = A_val[i - 1]
        # Calcul des équations du cours
        P_val[i] = A_val[i - 1] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
        B_val[i] = A_val[i - 1] * S_0_val[i] - A_val[i] * S_0_val[i] + B_val[i - 1] * (1 + r * dt)
        V_val[i] = Call_th(S_0_val[i], K, r, sigma, T, t_val[i])
        P_actu_val[i] = P_val[i] - (P0 - V0) * np.exp(r * t_val[i])
        
    
    # Calcul d'une liste contenant le PnL à chaque instant t
    PL_f[i] = P_actu_val[-1] - V_val[-1]
    
           
    plt.plot(t_val, V_val, label="Valeur de l'option")
    plt.plot(t_val, P_actu_val, label="Portefeuille de couverture actu")
    plt.xlabel("T")
    plt.ylabel("V")
    plt.legend()
    plt.title("Portfeuille de couverture avec modifications B0 et P0")
    plt.show()
    
#SimuCash(S0,r,K,T,N,sigma,rebal)