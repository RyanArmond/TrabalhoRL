import os
import sys
sys.modules["tensorflow"] = None

import matplotlib.pyplot as plt
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

from src.core.envs.KuaiRec.KuaiEnv import KuaiEnv
from utils_avaliacao import (
    carregar_curva_media_multiseed,
    plotar_curva_com_faixa,
    avaliar_aleatorio_multiseed,
    avaliar_modelo_multiseed,
)

env = Monitor(KuaiEnv())

# 1. Avaliações Multi-Seed (5 seeds de treino x 5 seeds de avaliação x 100 episódios)
recompensas_aleatorio, recompensas_aleatorio_std, turnos_aleatorio, turnos_aleatorio_std = avaliar_aleatorio_multiseed(env)

recompensas_dqn, recompensas_dqn_std, turnos_dqn, turnos_dqn_std, n_dqn = avaliar_modelo_multiseed(
    DQN, "modelos/Etapa1/DQN/dqn_seed{seed}", env, deterministico=True, is_maskable=False
)
recompensas_ppo, recompensas_ppo_std, turnos_ppo, turnos_ppo_std, n_ppo = avaliar_modelo_multiseed(
    PPO, "modelos/Etapa1/PPO/ppo_seed{seed}", env, deterministico=False, is_maskable=False
)

print("\n=== RESULTADOS MULTI-SEED — ETAPA 1 ===")
print(f"Aleatório (5 seeds)        -> Recompensa: {recompensas_aleatorio:.2f} ± {recompensas_aleatorio_std:.2f} | Turnos: {turnos_aleatorio:.1f} ± {turnos_aleatorio_std:.1f}")
print(f"DQN ({n_dqn} modelos x 5 eval)   -> Recompensa: {recompensas_dqn:.2f} ± {recompensas_dqn_std:.2f} | Turnos: {turnos_dqn:.1f} ± {turnos_dqn_std:.1f}")
print(f"PPO ({n_ppo} modelos x 5 eval)   -> Recompensa: {recompensas_ppo:.2f} ± {recompensas_ppo_std:.2f} | Turnos: {turnos_ppo:.1f} ± {turnos_ppo_std:.1f}")

os.makedirs("graficos/etapa1", exist_ok=True)

# 2. Gráfico 1: Curvas de Treinamento (Média ± DP entre seeds)
x_dqn, recompensas_media_dqn, recompensas_std_dqn, turnos_media_dqn, turnos_std_dqn, _ = carregar_curva_media_multiseed(
    "logs/Etapa1/DQN/dqn_seed{seed}.monitor.csv"
)
x_ppo, recompensas_media_ppo, recompensas_std_ppo, turnos_media_ppo, turnos_std_ppo, _ = carregar_curva_media_multiseed(
    "logs/Etapa1/PPO/ppo_seed{seed}.monitor.csv"
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
plotar_curva_com_faixa(axes[0], x_dqn, recompensas_media_dqn, recompensas_std_dqn, label="DQN", cor="tab:blue")
plotar_curva_com_faixa(axes[0], x_ppo, recompensas_media_ppo, recompensas_std_ppo, label="PPO", cor="tab:orange")
axes[0].axhline(recompensas_aleatorio, color="red", linestyle="--", linewidth=1.5, label=f"Aleatório ({recompensas_aleatorio:.1f})")
axes[0].set_title("Curva de Aprendizado (Multi-Seed) — Recompensa Acumulada")
axes[0].set_xlabel("Timesteps")
axes[0].set_ylabel("Recompensa Média (± DP)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

plotar_curva_com_faixa(axes[1], x_dqn, turnos_media_dqn, turnos_std_dqn, label="DQN", cor="tab:blue")
plotar_curva_com_faixa(axes[1], x_ppo, turnos_media_ppo, turnos_std_ppo, label="PPO", cor="tab:orange")
axes[1].axhline(turnos_aleatorio, color="red", linestyle="--", linewidth=1.5, label=f"Aleatório ({turnos_aleatorio:.1f})")
axes[1].set_title("Curva de Aprendizado (Multi-Seed) — Duração da Sessão")
axes[1].set_xlabel("Timesteps")
axes[1].set_ylabel("Turnos por Episódio (± DP)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa1/grafico_etapa1.png", dpi=150)

# 3. Gráfico 2: Barras de Avaliação com barras de erro (yerr)
agentes = ["Aleatório", "DQN", "PPO (estoc.)"]
cores = ["tab:gray", "tab:blue", "tab:orange"]

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
b1 = axes2[0].bar(
    agentes,
    [recompensas_aleatorio, recompensas_dqn, recompensas_ppo],
    yerr=[recompensas_aleatorio_std, recompensas_dqn_std, recompensas_ppo_std],
    capsize=5,
    color=cores,
    width=0.5,
)
axes2[0].set_title("Avaliação Multi-Seed — Recompensa Média")
axes2[0].set_ylabel("Recompensa Acumulada")
axes2[0].bar_label(b1, fmt="%.1f", padding=4)
axes2[0].margins(y=0.15)
axes2[0].set_ylim(bottom=0)
axes2[0].grid(axis="y", alpha=0.3)

b2 = axes2[1].bar(
    agentes,
    [turnos_aleatorio, turnos_dqn, turnos_ppo],
    yerr=[turnos_aleatorio_std, turnos_dqn_std, turnos_ppo_std],
    capsize=5,
    color=cores,
    width=0.5,
)
axes2[1].set_title("Avaliação Multi-Seed — Duração Média da Sessão")
axes2[1].set_ylabel("Turnos Médios")
axes2[1].bar_label(b2, fmt="%.1f", padding=4)
axes2[1].margins(y=0.15)
axes2[1].set_ylim(bottom=0)
axes2[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa1/grafico_avaliacao_etapa1.png", dpi=150)
print("Gráficos salvos em 'graficos/etapa1/'!")