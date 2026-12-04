import os
import sys
sys.modules["tensorflow"] = None

import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from src.core.envs.KuaiRec.KuaiEnv import KuaiEnv
from utils_avaliacao import (
    carregar_curva_media_multiseed,
    plotar_curva_com_faixa,
    avaliar_aleatorio_multiseed,
    avaliar_modelo_multiseed,
)


def mask_fn(env):
    return env.unwrapped.action_masks()


env_padrao = Monitor(KuaiEnv())
env_mask = ActionMasker(Monitor(KuaiEnv()), mask_fn)

# 1. Avaliações Multi-Seed
recompensas_aleatorio, recompensas_aleatorio_std, turnos_aleatorio, turnos_aleatorio_std = avaliar_aleatorio_multiseed(
    env_padrao
)
recompensas_ppo, recompensas_ppo_std, turnos_ppo, turnos_ppo_std, n_ppo = avaliar_modelo_multiseed(
    PPO, "modelos/Etapa1/PPO/ppo_seed{seed}", env_padrao, deterministico=False, is_maskable=False
)
recompensas_mppo_estoc, recompensas_mppo_estoc_std, turnos_mppo_estoc, turnos_mppo_estoc_std, n_mppo = avaliar_modelo_multiseed(
    MaskablePPO, "modelos/Etapa1_5/maskable_ppo_seed{seed}", env_mask, deterministico=False, is_maskable=True
)
recompensas_mppo_det, recompensas_mppo_det_std, turnos_mppo_det, turnos_mppo_det_std, _ = avaliar_modelo_multiseed(
    MaskablePPO, "modelos/Etapa1_5/maskable_ppo_seed{seed}", env_mask, deterministico=True, is_maskable=True
)

print("\n=== RESULTADOS MULTI-SEED — ETAPA 1.5 ===")
print(f"Aleatório (5 seeds)                 -> Recompensa: {recompensas_aleatorio:.2f} ± {recompensas_aleatorio_std:.2f} | Turnos: {turnos_aleatorio:.1f} ± {turnos_aleatorio_std:.1f}")
print(f"PPO estoc. ({n_ppo} modelos x 5 eval)      -> Recompensa: {recompensas_ppo:.2f} ± {recompensas_ppo_std:.2f} | Turnos: {turnos_ppo:.1f} ± {turnos_ppo_std:.1f}")
print(f"MaskablePPO estoc. ({n_mppo} mod. x 5 eval) -> Recompensa: {recompensas_mppo_estoc:.2f} ± {recompensas_mppo_estoc_std:.2f} | Turnos: {turnos_mppo_estoc:.1f} ± {turnos_mppo_estoc_std:.1f}")
print(f"MaskablePPO determ. ({n_mppo} mod. x 5 eval)-> Recompensa: {recompensas_mppo_det:.2f} ± {recompensas_mppo_det_std:.2f} | Turnos: {turnos_mppo_det:.1f} ± {turnos_mppo_det_std:.1f}")

os.makedirs("graficos/etapa1", exist_ok=True)

# 2. Gráfico 1: Curvas de Treino (PPO vs MaskablePPO)
x_ppo, recompensas_media_ppo, recompensas_std_ppo, turnos_media_ppo, turnos_std_ppo, _ = carregar_curva_media_multiseed(
    "logs/Etapa1/PPO/ppo_seed{seed}.monitor.csv"
)
x_mppo, recompensas_media_mppo, recompensas_std_mppo, turnos_media_mppo, turnos_std_mppo, _ = carregar_curva_media_multiseed(
    "logs/Etapa1_5/maskable_ppo_seed{seed}.monitor.csv"
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
plotar_curva_com_faixa(axes[0], x_ppo, recompensas_media_ppo, recompensas_std_ppo, label="PPO (sem máscara)", cor="tab:orange")
plotar_curva_com_faixa(axes[0], x_mppo, recompensas_media_mppo, recompensas_std_mppo, label="MaskablePPO (com máscara)", cor="tab:green")
axes[0].axhline(recompensas_aleatorio, color="red", linestyle="--", linewidth=1.5, label=f"Aleatório ({recompensas_aleatorio:.1f})")
axes[0].set_title("Curva de Treino (Multi-Seed) — Recompensa Acumulada")
axes[0].set_xlabel("Timesteps")
axes[0].set_ylabel("Recompensa Média (± DP)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

plotar_curva_com_faixa(axes[1], x_ppo, turnos_media_ppo, turnos_std_ppo, label="PPO (sem máscara)", cor="tab:orange")
plotar_curva_com_faixa(axes[1], x_mppo, turnos_media_mppo, turnos_std_mppo, label="MaskablePPO (com máscara)", cor="tab:green")
axes[1].axhline(turnos_aleatorio, color="red", linestyle="--", linewidth=1.5, label=f"Aleatório ({turnos_aleatorio:.1f})")
axes[1].set_title("Curva de Treino (Multi-Seed) — Duração da Sessão (Turnos)")
axes[1].set_xlabel("Timesteps")
axes[1].set_ylabel("Turnos por Episódio (± DP)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa1/grafico_treino_1_5.png", dpi=150)

# 3. Gráfico 2: Barras de Avaliação com barras de erro
agentes = ["Aleatório", "PPO (estoc.)", "MaskablePPO\n(estoc.)", "MaskablePPO\n(determ.)"]
cores = ["tab:gray", "tab:orange", "tab:blue", "tab:green"]

fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
b1 = axes2[0].bar(
    agentes,
    [recompensas_aleatorio, recompensas_ppo, recompensas_mppo_estoc, recompensas_mppo_det],
    yerr=[recompensas_aleatorio_std, recompensas_ppo_std, recompensas_mppo_estoc_std, recompensas_mppo_det_std],
    capsize=5,
    color=cores,
    width=0.5,
)
axes2[0].set_title("Avaliação Multi-Seed (Etapa 1.5) — Recompensa Média")
axes2[0].set_ylabel("Recompensa Acumulada")
axes2[0].bar_label(b1, fmt="%.1f", padding=4)
axes2[0].margins(y=0.15)
axes2[0].set_ylim(bottom=0)
axes2[0].grid(axis="y", alpha=0.3)

b2 = axes2[1].bar(
    agentes,
    [turnos_aleatorio, turnos_ppo, turnos_mppo_estoc, turnos_mppo_det],
    yerr=[turnos_aleatorio_std, turnos_ppo_std, turnos_mppo_estoc_std, turnos_mppo_det_std],
    capsize=5,
    color=cores,
    width=0.5,
)
axes2[1].set_title("Avaliação Multi-Seed (Etapa 1.5) — Duração Média da Sessão")
axes2[1].set_ylabel("Turnos Médios")
axes2[1].bar_label(b2, fmt="%.1f", padding=4)
axes2[1].margins(y=0.15)
axes2[1].set_ylim(bottom=0)
axes2[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa1/grafico_avaliacao_1_5.png", dpi=150)
print("Gráficos salvos em 'graficos/etapa1/'!")