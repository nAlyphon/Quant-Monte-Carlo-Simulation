import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")   


# ------------------------------------------------------------
# GPU (CuPy) optionnel
# ------------------------------------------------------------

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False


# ------------------------------------------------------------
# Payoffs vectorisés (CPU ou GPU via xp)
# ------------------------------------------------------------

def payoff_european_xp(ST, K, typ, xp):
    if typ == "Call":
        return xp.maximum(ST - K, 0.0)
    else:
        return xp.maximum(K - ST, 0.0)


def payoff_asian_xp(paths, K, typ, xp):
    avg = xp.mean(paths, axis=1)
    if typ == "Call":
        return xp.maximum(avg - K, 0.0)
    else:
        return xp.maximum(K - avg, 0.0)


def payoff_lookback_xp(paths, K, typ, xp):
    if typ == "Call":
        mx = xp.max(paths, axis=1)
        return xp.maximum(mx - K, 0.0)
    else:
        mn = xp.min(paths, axis=1)
        return xp.maximum(K - mn, 0.0)


def payoff_barrier_xp(paths, K, typ, barrier, barrier_type, xp):
    """
    barrier_type ∈ {"UpOut","UpIn","DownOut","DownIn"}
    """
    ST = paths[:, -1]

    if "Up" in barrier_type:
        hit = xp.max(paths, axis=1) >= barrier
    else:
        hit = xp.min(paths, axis=1) <= barrier

    raw = payoff_european_xp(ST, K, typ, xp)

    if "Out" in barrier_type:
        # knock-out : si barrière touchée, payoff = 0
        raw = xp.where(hit, 0.0, raw)
    else:
        # knock-in : si barrière jamais touchée, payoff = 0
        raw = xp.where(hit, raw, 0.0)

    return raw


# ------------------------------------------------------------
# Monte Carlo Black–Scholes (CPU ou GPU)
# ------------------------------------------------------------

def monte_carlo_bs(
    S0,
    K,
    T,
    r,
    sigma,
    n_sim,
    steps,
    option_style,   # "Européenne", "Asiatique", "Lookback", "Barrière"
    call_put,       # "Call" ou "Put"
    mc_method,      # "plain" ou "antithetic"
    barrier=None,
    barrier_type=None,  # "UpOut","UpIn","DownOut","DownIn"
    use_gpu=False
):
    """
    Monte Carlo vectorisé, avec option GPU (CuPy).
    """
    # Choix backend : NumPy ou CuPy
    xp = cp if (use_gpu and HAS_CUPY) else np

    # Gestion antithetic
    if mc_method == "antithetic":
        n_base = (n_sim + 1) // 2
        use_antithetic = True
    else:
        n_base = n_sim
        use_antithetic = False

    dt = T / steps
    drift = (r - 0.5 * sigma**2) * dt
    vol_dt = sigma * (dt ** 0.5)

    # Simule Z pour tous les pas d'un coup : shape (n_base, steps)
    Z = xp.random.standard_normal((n_base, steps))

    if use_antithetic:
        Z_full = xp.concatenate([Z, -Z], axis=0)
        Z_full = Z_full[:n_sim, :]
    else:
        Z_full = Z

    # Construire les trajectoires lognormales : shape (n_sim, steps+1)
    n_final = Z_full.shape[0]
    S = xp.empty((n_final, steps + 1), dtype=float)
    S[:, 0] = S0

    for t in range(steps):
        # S_{t+1} = S_t * exp((r - 0.5σ²)Δt + σ√Δt * Z_t)
        S[:, t+1] = S[:, t] * xp.exp(drift + vol_dt * Z_full[:, t])

    # Payoff selon le type d'option
    if option_style == "Européenne":
        payoffs = payoff_european_xp(S[:, -1], K, call_put, xp)
    elif option_style == "Asiatique":
        payoffs = payoff_asian_xp(S, K, call_put, xp)
    elif option_style == "Lookback":
        payoffs = payoff_lookback_xp(S, K, call_put, xp)
    elif option_style == "Barrière":
        if barrier is None or barrier_type is None:
            return float("nan")
        payoffs = payoff_barrier_xp(S, K, call_put, barrier, barrier_type, xp)
    else:
        return float("nan")

    disc = xp.exp(-r * T)
    price_xp = disc * xp.mean(payoffs)

    # Conversion éventuelle GPU -> CPU
    if xp is cp:
        return float(cp.asnumpy(price_xp))
    else:
        return float(price_xp)


# ------------------------------------------------------------
# Tkinter interface
# ------------------------------------------------------------

def run_calculation():
    # Lecture des entrées
    try:
        S0 = float(entry_S0.get())
        K = float(entry_K.get())
        r = float(entry_r.get())
        sigma = float(entry_sigma.get())
        T = float(entry_T.get())
        n_sim = int(entry_sim.get())
        steps = int(entry_steps.get())
    except Exception:
        messagebox.showerror("Erreur", "Paramètres numériques invalides.")
        return

    option_style = option_type.get()      # "Européenne", ...
    call_put = cp_type.get()             # "Call"/"Put"
    mc_method = method_type.get()        # "plain"/"antithetic"
    use_gpu = gpu_var.get()

    barrier = None
    barrier_kind = None
    if option_style == "Barrière":
        try:
            barrier = float(entry_barrier.get())
        except Exception:
            messagebox.showerror("Erreur", "Niveau de barrière invalide.")
            return
        barrier_kind = barrier_dir.get()

    # Vérification GPU
    if use_gpu and not HAS_CUPY:
        messagebox.showwarning(
            "GPU indisponible",
            "CuPy n'est pas installé ou aucun GPU compatible n'est détecté.\n"
            "Le calcul sera effectué sur CPU (NumPy)."
        )
        use_gpu = False

    # Lancer le pricing
    try:
        price = monte_carlo_bs(
            S0=S0,
            K=K,
            T=T,
            r=r,
            sigma=sigma,
            n_sim=n_sim,
            steps=steps,
            option_style=option_style,
            call_put=call_put,
            mc_method=mc_method,
            barrier=barrier,
            barrier_type=barrier_kind,
            use_gpu=use_gpu
        )
    except Exception as e:
        messagebox.showerror("Erreur pendant le calcul", str(e))
        return

    result_label.config(text=f"Prix estimé : {price:.6f}")

def run_greeks():
    try:
        S0 = float(entry_S0.get())
        K = float(entry_K.get())
        r = float(entry_r.get())
        sigma = float(entry_sigma.get())
        T = float(entry_T.get())
        n_sim = int(entry_sim.get())
        steps = int(entry_steps.get())
    except:
        messagebox.showerror("Erreur", "Paramètres invalides.")
        return

    option_style = option_type.get()
    call_put = cp_type.get()
    mc_method = method_type.get()
    use_gpu = gpu_var.get()

    # Pour barrière
    barrier = None
    barrier_kind = None
    if option_style == "Barrière":
        barrier = float(entry_barrier.get())
        barrier_kind = barrier_dir.get()

    # Petits déplacements (bump)
    dS = 1e-4 * S0
    dSigma = 1e-4 * sigma

    # Prix de base
    P0 = monte_carlo_bs(S0, K, T, r, sigma,
                        n_sim, steps,
                        option_style, call_put,
                        mc_method, barrier, barrier_kind,
                        use_gpu)

    # Delta
    P_up = monte_carlo_bs(S0 + dS, K, T, r, sigma,
                          n_sim, steps,
                          option_style, call_put,
                          mc_method, barrier, barrier_kind,
                          use_gpu)
    P_down = monte_carlo_bs(S0 - dS, K, T, r, sigma,
                            n_sim, steps,
                            option_style, call_put,
                            mc_method, barrier, barrier_kind,
                            use_gpu)
    Delta = (P_up - P_down) / (2 * dS)

    # Gamma
    Gamma = (P_up - 2 * P0 + P_down) / (dS**2)

    # Vega
    P_vol_up = monte_carlo_bs(S0, K, T, r, sigma + dSigma,
                              n_sim, steps,
                              option_style, call_put,
                              mc_method, barrier, barrier_kind,
                              use_gpu)
    P_vol_down = monte_carlo_bs(S0, K, T, r, sigma - dSigma,
                                n_sim, steps,
                                option_style, call_put,
                                mc_method, barrier, barrier_kind,
                                use_gpu)
    Vega = (P_vol_up - P_vol_down) / (2 * dSigma)

    messagebox.showinfo(
        "Greeks",
        f"Delta : {Delta:.6f}\nGamma : {Gamma:.6f}\nVega  : {Vega:.6f}"
    )


# ------------------------------------------------------------
# Fenêtre Tkinter
# ------------------------------------------------------------

root = tk.Tk()
import matplotlib.pyplot as plt

def show_plots():
    try:
        S0 = float(entry_S0.get())
        K = float(entry_K.get())
        r = float(entry_r.get())
        sigma = float(entry_sigma.get())
        T = float(entry_T.get())
        n_sim = int(entry_sim.get())
        steps = int(entry_steps.get())
    except:
        messagebox.showerror("Erreur", "Paramètres invalides.")
        return

    dt = T / steps
    times = np.linspace(0, T, steps+1)

    # Trajectoires simulées
    Z = np.random.standard_normal((50, steps))
    S = np.zeros((50, steps+1))
    S[:, 0] = S0
    for t in range(steps):
        S[:, t+1] = S[:, t] * np.exp((r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z[:, t])

    # Préparation de la figure avec 3 sous-graphiques
    fig, axes = plt.subplots(3, 1, figsize=(8, 10))
    
    # 1) Trajectoires
    ax = axes[0]
    for i in range(50):
        ax.plot(times, S[i], alpha=0.5)
    ax.set_title("Trajectoires simulées (Black-Scholes)")
    ax.set_xlabel("Temps")
    ax.set_ylabel("Prix du sous-jacent")
    ax.grid(True)

    # 2) Histogramme des prix finaux
    ax = axes[1]
    ax.hist(S[:, -1], bins=30, edgecolor='k')
    ax.set_title("Distribution des prix finaux S(T)")
    ax.set_xlabel("S(T)")
    ax.set_ylabel("Fréquence")
    ax.grid(True)

    # 3) Convergence Monte-Carlo
    payoffs = []
    prix_mc = np.zeros(n_sim)
    for i in range(n_sim):
        Z = np.random.normal(0, np.sqrt(dt), steps)
        S_t = S0
        for z in Z:
            S_t *= np.exp((r - 0.5*sigma**2)*dt + sigma*z)
        payoff = max(S_t - K, 0)
        payoffs.append(np.exp(-r*T)*payoff)
        prix_mc[i] = np.mean(payoffs)

    ax = axes[2]
    ax.plot(prix_mc)
    ax.set_title("Convergence du prix Monte-Carlo")
    ax.set_xlabel("Nombre de simulations")
    ax.set_ylabel("Prix estimé")
    ax.grid(True)

    plt.tight_layout()
    plt.show()


root.title("Monte-Carlo Finance (CPU / GPU)")

frame = tk.Frame(root)
frame.pack(padx=10, pady=10)

# Paramètres numériques
tk.Label(frame, text="S0").grid(row=0, column=0, sticky="w")
entry_S0 = tk.Entry(frame); entry_S0.insert(0, "100"); entry_S0.grid(row=0, column=1)

tk.Label(frame, text="K").grid(row=1, column=0, sticky="w")
entry_K = tk.Entry(frame); entry_K.insert(0, "100"); entry_K.grid(row=1, column=1)

tk.Label(frame, text="r (taux)").grid(row=2, column=0, sticky="w")
entry_r = tk.Entry(frame); entry_r.insert(0, "0.05"); entry_r.grid(row=2, column=1)

tk.Label(frame, text="σ (vol)").grid(row=3, column=0, sticky="w")
entry_sigma = tk.Entry(frame); entry_sigma.insert(0, "0.2"); entry_sigma.grid(row=3, column=1)

tk.Label(frame, text="T (années)").grid(row=4, column=0, sticky="w")
entry_T = tk.Entry(frame); entry_T.insert(0, "1"); entry_T.grid(row=4, column=1)

tk.Label(frame, text="Simulations").grid(row=5, column=0, sticky="w")
entry_sim = tk.Entry(frame); entry_sim.insert(0, "50000"); entry_sim.grid(row=5, column=1)

tk.Label(frame, text="Steps").grid(row=6, column=0, sticky="w")
entry_steps = tk.Entry(frame); entry_steps.insert(0, "100"); entry_steps.grid(row=6, column=1)

# Type d'option
tk.Label(frame, text="Type d'option").grid(row=7, column=0, sticky="w")
option_type = ttk.Combobox(frame, values=["Européenne", "Asiatique", "Lookback", "Barrière"], state="readonly")
option_type.set("Européenne")
option_type.grid(row=7, column=1)

# Call / Put
tk.Label(frame, text="Call / Put").grid(row=8, column=0, sticky="w")
cp_type = ttk.Combobox(frame, values=["Call", "Put"], state="readonly")
cp_type.set("Call")
cp_type.grid(row=8, column=1)

# Paramètres barrière
tk.Label(frame, text="Barrière").grid(row=9, column=0, sticky="w")
entry_barrier = tk.Entry(frame); entry_barrier.insert(0, "120"); entry_barrier.grid(row=9, column=1)

tk.Label(frame, text="Type barrière").grid(row=10, column=0, sticky="w")
barrier_dir = ttk.Combobox(frame, values=["UpOut", "UpIn", "DownOut", "DownIn"], state="readonly")
barrier_dir.set("UpOut")
barrier_dir.grid(row=10, column=1)

# Méthode Monte Carlo
tk.Label(frame, text="Méthode MC").grid(row=11, column=0, sticky="w")
method_type = ttk.Combobox(frame, values=["plain", "antithetic"], state="readonly")
method_type.set("plain")
method_type.grid(row=11, column=1)

# GPU checkbox
gpu_var = tk.BooleanVar(value=False)
gpu_check = tk.Checkbutton(root, text="Utiliser le GPU (CuPy)", variable=gpu_var)
gpu_check.pack(pady=5)

# Bouton calcul
button = tk.Button(root, text="Calculer", command=run_calculation)
button.pack(pady=10)
button_greeks = tk.Button(root, text="Greeks", command=run_greeks)
button_greeks.pack(pady=5)


# Bouton graphiques
button_plot = tk.Button(root, text="Graphiques", command=show_plots)
button_plot.pack(pady=5)

# Résultat
result_label = tk.Label(root, text="Prix estimé : ")
result_label.pack(pady=10)

root.mainloop()

