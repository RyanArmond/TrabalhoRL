import os
import sys
sys.modules["tensorflow"] = None

import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib.common.maskable.evaluation import evaluate_policy as evaluate_maskable_policy

from src.core.envs.KuaiRec.KuaiEnv import KuaiEnv


def mask_fn(env):
    return env.unwrapped.action_masks()


# Configuração das 4 escalas (obs_mode="media_5")
experimentos = [
    ("original", "Original (1411u, 3327v)", "modelos/mppo_media_5",      "logs/mppo_media_5.monitor.csv",      "tab:blue"),
    ("1/2",      "1/2 (705u, 1663v)",       "modelos/mppo_media_5_1_2",  "logs/mppo_media_5_1_2.monitor.csv",  "tab:orange"),
    ("1/5",      "1/5 (282u, 665v)",        "modelos/mppo_media_5_1_5",  "logs/mppo_media_5_1_5.monitor.csv",  "tab:green"),
    ("1/10",     "1/10 (141u, 332v)",       "modelos/mppo_media_5_1_10", "logs/mppo_media_5_1_10.monitor.csv", "tab:purple"),
]

print("\n=== RESULTADOS DA AVALIAÇÃO - ETAPA 3 (obs_mode='media_5' | 100 Episódios)")
print(
    f"{'Escala':<24} | {'Aleatorio (Recomp. / Turnos)':<28} | "
    f"{'Estocastico (Recomp. / Turnos)':<32} | {'Deterministico (Recomp. / Turnos)'}"
)
print("=" * 124)

resultados = {
    "rotulos": [],
    "recompensas_aleatorio": [],
    "turnos_aleatorio": [],
    "recompensas_estoc": [],
    "turnos_estoc": [],
    "recompensas_det": [],
    "turnos_det": [],
}

for escala, rotulo, caminho_modelo, _, _ in experimentos:
    env_mask = ActionMasker(Monitor(KuaiEnv(obs_mode="media_5", escala=escala)), mask_fn)
    modelo = MaskablePPO.load(caminho_modelo, env=env_mask)

    # Agente Aleatório na mesma escala (100 episódios, seed=7)
    recompensas_aleatorio, turnos_aleatorio = [], []
    random.seed(7)
    env_mask.action_space.seed(7)
    
    for _ in range(100):
        obs, _ = env_mask.reset()
        done = False
        while not done:
            acao = env_mask.action_space.sample()
            obs, reward, terminated, truncated, info = env_mask.step(acao)
            done = terminated or truncated
        recompensas_aleatorio.append(info["cum_reward"])
        turnos_aleatorio.append(env_mask.unwrapped.total_turn)

    # MaskablePPO Estocástico
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    recompensas_estoc, turnos_estoc = evaluate_maskable_policy(
        modelo, env_mask, n_eval_episodes=100, deterministic=False, return_episode_rewards=True
    )
    
    # MaskablePPO Determinístico
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    recompensas_det, turnos_det = evaluate_maskable_policy(
        modelo, env_mask, n_eval_episodes=100, deterministic=True, return_episode_rewards=True
    )

    print(
        f"{rotulo:<24} | "
        f"{np.mean(recompensas_aleatorio):5.2f} ± {np.std(recompensas_aleatorio):4.2f} / {np.mean(turnos_aleatorio):4.1f} turnos | "
        f"{np.mean(recompensas_estoc):6.2f} ± {np.std(recompensas_estoc):5.2f} / {np.mean(turnos_estoc):4.1f} turnos  | "
        f"{np.mean(recompensas_det):6.2f} ± {np.std(recompensas_det):5.2f} / {np.mean(turnos_det):4.1f} turnos"
    )

    resultados["rotulos"].append(rotulo)
    resultados["recompensas_aleatorio"].append(np.mean(recompensas_aleatorio))
    resultados["turnos_aleatorio"].append(np.mean(turnos_aleatorio))
    resultados["recompensas_estoc"].append(np.mean(recompensas_estoc))
    resultados["turnos_estoc"].append(np.mean(turnos_estoc))
    resultados["recompensas_det"].append(np.mean(recompensas_det))
    resultados["turnos_det"].append(np.mean(turnos_det))

os.makedirs("graficos/etapa3", exist_ok=True)

# Gráfico 1: Curvas de Treinamento (4 escalas sobrepostas)
janela = 50
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

for _, rotulo, _, caminho_log, cor in experimentos:
    df = pd.read_csv(caminho_log, skiprows=1)
    df["timesteps"] = df["l"].cumsum()
    axes[0].plot(df["timesteps"], df["r"].rolling(janela, min_periods=1).mean(), label=rotulo, color=cor, linewidth=2)
    axes[1].plot(df["timesteps"], df["l"].rolling(janela, min_periods=1).mean(), label=rotulo, color=cor, linewidth=2)

axes[0].set_title("Curva de Treino (Etapa 3 — media_5) — Recompensa Acumulada")
axes[0].set_xlabel("Timesteps")
axes[0].set_ylabel("Recompensa Média (Média Móvel)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].set_title("Curva de Treino (Etapa 3 — media_5) — Duração da Sessão (Turnos)")
axes[1].set_xlabel("Timesteps")
axes[1].set_ylabel("Turnos por Episódio (Média Móvel)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa3/grafico_treino_etapa3.png", dpi=150)

# Gráfico 2: Comparação dos 100 Episódios de Avaliação nas 4 Escalas
x = np.arange(len(resultados["rotulos"]))
largura = 0.25

fig2, axes2 = plt.subplots(1, 2, figsize=(15, 5.5))

b0 = axes2[0].bar(x - largura, resultados["recompensas_aleatorio"], largura, label="Aleatório", color="tab:gray")
b1 = axes2[0].bar(x, resultados["recompensas_estoc"], largura, label="Estocástico", color="tab:blue")
b2 = axes2[0].bar(x + largura, resultados["recompensas_det"], largura, label="Determinístico", color="tab:green")
axes2[0].set_title("Avaliação (100 Episódios) — Recompensa Acumulada por Escala")
axes2[0].set_xticks(x)
axes2[0].set_xticklabels(resultados["rotulos"], rotation=15, ha="right")
axes2[0].set_ylabel("Recompensa Média")
axes2[0].bar_label(b0, fmt="%.1f", padding=2, fontsize=8)
axes2[0].bar_label(b1, fmt="%.1f", padding=2, fontsize=8)
axes2[0].bar_label(b2, fmt="%.1f", padding=2, fontsize=8)
axes2[0].legend()
axes2[0].grid(axis="y", alpha=0.3)

b3 = axes2[1].bar(x - largura, resultados["turnos_aleatorio"], largura, label="Aleatório", color="tab:gray")
b4 = axes2[1].bar(x, resultados["turnos_estoc"], largura, label="Estocástico", color="tab:blue")
b5 = axes2[1].bar(x + largura, resultados["turnos_det"], largura, label="Determinístico", color="tab:green")
axes2[1].set_title("Avaliação (100 Episódios) — Duração Média da Sessão por Escala")
axes2[1].set_xticks(x)
axes2[1].set_xticklabels(resultados["rotulos"], rotation=15, ha="right")
axes2[1].set_ylabel("Turnos Médios")
axes2[1].bar_label(b3, fmt="%.1f", padding=2, fontsize=8)
axes2[1].bar_label(b4, fmt="%.1f", padding=2, fontsize=8)
axes2[1].bar_label(b5, fmt="%.1f", padding=2, fontsize=8)
axes2[1].legend()
axes2[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa3/grafico_avaliacao_etapa3.png", dpi=150)

print("\nGráficos salvos em 'graficos/etapa3/grafico_treino_etapa3.png' e 'graficos/etapa3/grafico_avaliacao_etapa3.png'!")