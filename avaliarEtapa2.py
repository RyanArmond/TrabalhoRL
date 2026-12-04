import os
import sys
sys.modules["tensorflow"] = None

import numpy as np
import matplotlib.pyplot as plt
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


experimentos = [
    ("original",  "Original (IDs)",             "modelos/Etapa1_5/maskable_ppo_seed{seed}",           "logs/Etapa1_5/maskable_ppo_seed{seed}.monitor.csv",           "tab:gray"),
    ("ultimo",    "Usuário + Último Vídeo",     "modelos/Etapa2/Ultimo/mppo_ultimo_seed{seed}",       "logs/Etapa2/Ultimo/mppo_ultimo_seed{seed}.monitor.csv",       "tab:blue"),
    ("ultimos_5", "Usuário + Últimos 5 Vídeos", "modelos/Etapa2/Ultimos_5/mppo_ultimos_5_seed{seed}", "logs/Etapa2/Ultimos_5/mppo_ultimos_5_seed{seed}.monitor.csv", "tab:orange"),
    ("media_5",   "Usuário + Média 5 Vídeos",   "modelos/Etapa2/Media_5/mppo_media_5_seed{seed}",     "logs/Etapa2/Media_5/mppo_media_5_seed{seed}.monitor.csv",     "tab:green"),
]

# 1. Agente Aleatório Multi-Seed
env_aleatorio = Monitor(KuaiEnv(obs_mode="original"))
recompensas_aleatorio, recompensas_aleatorio_std, turnos_aleatorio, turnos_aleatorio_std = avaliar_aleatorio_multiseed(
    env_aleatorio
)

print("\n=== RESULTADOS MULTI-SEED — ETAPA 2 ===")
print(f"{'Agente / Observação':<30} | {'Estocástico (Recomp. / Turnos)':<34} | {'Determinístico (Recomp. / Turnos)'}")
print("-" * 105)
print(
    f"{'Aleatório':<30} | "
    f"{recompensas_aleatorio:6.2f} ± {recompensas_aleatorio_std:5.2f} / {turnos_aleatorio:4.1f} ± {turnos_aleatorio_std:3.1f} t  | -"
)

resultados_avaliacao = {
    "rotulos": [],
    "recompensas_estoc": [], "recompensas_estoc_std": [],
    "turnos_estoc": [],      "turnos_estoc_std": [],
    "recompensas_det": [],   "recompensas_det_std": [],
    "turnos_det": [],        "turnos_det_std": [],
}

# 2. Avaliar os 4 modos Multi-Seed
for modo, rotulo, padrao_modelo, _, _ in experimentos:
    env_mask = ActionMasker(Monitor(KuaiEnv(obs_mode=modo)), mask_fn)

    recompensas_estoc, recompensas_estoc_std, turnos_estoc, turnos_estoc_std, _ = avaliar_modelo_multiseed(
        MaskablePPO, padrao_modelo, env_mask, deterministico=False, is_maskable=True
    )
    recompensas_det, recompensas_det_std, turnos_det, turnos_det_std, _ = avaliar_modelo_multiseed(
        MaskablePPO, padrao_modelo, env_mask, deterministico=True, is_maskable=True
    )

    print(
        f"{rotulo:<30} | "
        f"{recompensas_estoc:6.2f} ± {recompensas_estoc_std:5.2f} / {turnos_estoc:4.1f} ± {turnos_estoc_std:3.1f} t  | "
        f"{recompensas_det:6.2f} ± {recompensas_det_std:5.2f} / {turnos_det:4.1f} ± {turnos_det_std:3.1f} t"
    )

    resultados_avaliacao["rotulos"].append(rotulo)
    resultados_avaliacao["recompensas_estoc"].append(recompensas_estoc)
    resultados_avaliacao["recompensas_estoc_std"].append(recompensas_estoc_std)
    resultados_avaliacao["turnos_estoc"].append(turnos_estoc)
    resultados_avaliacao["turnos_estoc_std"].append(turnos_estoc_std)
    resultados_avaliacao["recompensas_det"].append(recompensas_det)
    resultados_avaliacao["recompensas_det_std"].append(recompensas_det_std)
    resultados_avaliacao["turnos_det"].append(turnos_det)
    resultados_avaliacao["turnos_det_std"].append(turnos_det_std)

os.makedirs("graficos/etapa2", exist_ok=True)

# 3. Gráfico 1: Curvas de Treinamento Multi-Seed
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
for _, rotulo, _, padrao_log, cor in experimentos:
    x, recompensas_media, recompensas_std, turnos_media, turnos_std, _ = carregar_curva_media_multiseed(padrao_log)
    plotar_curva_com_faixa(axes[0], x, recompensas_media, recompensas_std, label=rotulo, cor=cor)
    plotar_curva_com_faixa(axes[1], x, turnos_media, turnos_std, label=rotulo, cor=cor)

axes[0].axhline(recompensas_aleatorio, color="red", linestyle="--", linewidth=1.5, label=f"Aleatório ({recompensas_aleatorio:.1f})")
axes[0].set_title("Curva de Treino Multi-Seed (Etapa 2) — Recompensa Acumulada")
axes[0].set_xlabel("Timesteps")
axes[0].set_ylabel("Recompensa Média (± DP)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].axhline(turnos_aleatorio, color="red", linestyle="--", linewidth=1.5, label=f"Aleatório ({turnos_aleatorio:.1f})")
axes[1].set_title("Curva de Treino Multi-Seed (Etapa 2) — Duração da Sessão (Turnos)")
axes[1].set_xlabel("Timesteps")
axes[1].set_ylabel("Turnos por Episódio (± DP)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa2/grafico_treino_etapa2.png", dpi=150)

# 4. Gráfico 2: Barras de Avaliação Multi-Seed com barras de erro
x = np.arange(len(resultados_avaliacao["rotulos"]))
largura = 0.35

fig2, axes2 = plt.subplots(1, 2, figsize=(15, 5.5))

b1 = axes2[0].bar(
    x - largura / 2, resultados_avaliacao["recompensas_estoc"], largura,
    yerr=resultados_avaliacao["recompensas_estoc_std"], capsize=4, label="Estocástico", color="tab:blue"
)
b2 = axes2[0].bar(
    x + largura / 2, resultados_avaliacao["recompensas_det"], largura,
    yerr=resultados_avaliacao["recompensas_det_std"], capsize=4, label="Determinístico", color="tab:green"
)
axes2[0].axhline(recompensas_aleatorio, color="red", linestyle="--", linewidth=1.5, label=f"Aleatório ({recompensas_aleatorio:.1f})")
axes2[0].set_title("Avaliação Multi-Seed (Etapa 2) — Recompensa Acumulada Média")
axes2[0].set_xticks(x)
axes2[0].set_xticklabels(resultados_avaliacao["rotulos"], rotation=15, ha="right")
axes2[0].set_ylabel("Recompensa Média (± DP)")
axes2[0].bar_label(b1, fmt="%.1f", padding=3, fontsize=8.5)
axes2[0].bar_label(b2, fmt="%.1f", padding=3, fontsize=8.5)
axes2[0].margins(y=0.15)
axes2[0].set_ylim(bottom=0)
axes2[0].legend()
axes2[0].grid(axis="y", alpha=0.3)

b3 = axes2[1].bar(
    x - largura / 2, resultados_avaliacao["turnos_estoc"], largura,
    yerr=resultados_avaliacao["turnos_estoc_std"], capsize=4, label="Estocástico", color="tab:blue"
)
b4 = axes2[1].bar(
    x + largura / 2, resultados_avaliacao["turnos_det"], largura,
    yerr=resultados_avaliacao["turnos_det_std"], capsize=4, label="Determinístico", color="tab:green"
)
axes2[1].axhline(turnos_aleatorio, color="red", linestyle="--", linewidth=1.5, label=f"Aleatório ({turnos_aleatorio:.1f})")
axes2[1].set_title("Avaliação Multi-Seed (Etapa 2) — Duração Média da Sessão")
axes2[1].set_xticks(x)
axes2[1].set_xticklabels(resultados_avaliacao["rotulos"], rotation=15, ha="right")
axes2[1].set_ylabel("Turnos Médios (± DP)")
axes2[1].bar_label(b3, fmt="%.1f", padding=3, fontsize=8.5)
axes2[1].bar_label(b4, fmt="%.1f", padding=3, fontsize=8.5)
axes2[1].margins(y=0.15)
axes2[1].set_ylim(bottom=0)
axes2[1].legend()
axes2[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa2/grafico_avaliacao_etapa2.png", dpi=150)
print("\nGráficos salvos em 'graficos/etapa2/'!")