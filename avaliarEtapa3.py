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
    ("original", "Original (1411u, 3327v)", "modelos/Etapa2/Media_5/mppo_media_5_seed{seed}",   "logs/Etapa2/Media_5/mppo_media_5_seed{seed}.monitor.csv",   "tab:blue"),
    ("1/2",      "1/2 (705u, 1663v)",       "modelos/Etapa3/1_2/mppo_media_5_1_2_seed{seed}",   "logs/Etapa3/1_2/mppo_media_5_1_2_seed{seed}.monitor.csv",   "tab:orange"),
    ("1/5",      "1/5 (282u, 665v)",        "modelos/Etapa3/1_5/mppo_media_5_1_5_seed{seed}",   "logs/Etapa3/1_5/mppo_media_5_1_5_seed{seed}.monitor.csv",   "tab:green"),
    ("1/10",     "1/10 (141u, 332v)",       "modelos/Etapa3/1_10/mppo_media_5_1_10_seed{seed}", "logs/Etapa3/1_10/mppo_media_5_1_10_seed{seed}.monitor.csv", "tab:purple"),
]

print("\n=== RESULTADOS MULTI-SEED — ETAPA 3 (obs_mode='media_5') ===")
print(
    f"{'Escala':<24} | {'Aleatório (Recomp. / Turnos)':<30} | "
    f"{'Estocástico (Recomp. / Turnos)':<34} | {'Determinístico (Recomp. / Turnos)'}"
)
print("=" * 130)

resultados = {
    "rotulos": [],
    "recompensas_aleatorio": [], "recompensas_aleatorio_std": [],
    "turnos_aleatorio": [],      "turnos_aleatorio_std": [],
    "recompensas_estoc": [],     "recompensas_estoc_std": [],
    "turnos_estoc": [],          "turnos_estoc_std": [],
    "recompensas_det": [],       "recompensas_det_std": [],
    "turnos_det": [],            "turnos_det_std": [],
}

for escala, rotulo, padrao_modelo, _, _ in experimentos:
    env_mask = ActionMasker(Monitor(KuaiEnv(obs_mode="media_5", escala=escala)), mask_fn)

    recompensas_aleatorio, recompensas_aleatorio_std, turnos_aleatorio, turnos_aleatorio_std = avaliar_aleatorio_multiseed(
        env_mask
    )
    recompensas_estoc, recompensas_estoc_std, turnos_estoc, turnos_estoc_std, _ = avaliar_modelo_multiseed(
        MaskablePPO, padrao_modelo, env_mask, deterministico=False, is_maskable=True
    )
    recompensas_det, recompensas_det_std, turnos_det, turnos_det_std, _ = avaliar_modelo_multiseed(
        MaskablePPO, padrao_modelo, env_mask, deterministico=True, is_maskable=True
    )

    print(
        f"{rotulo:<24} | "
        f"{recompensas_aleatorio:5.2f} ± {recompensas_aleatorio_std:4.2f} / {turnos_aleatorio:4.1f} ± {turnos_aleatorio_std:3.1f} t | "
        f"{recompensas_estoc:6.2f} ± {recompensas_estoc_std:5.2f} / {turnos_estoc:4.1f} ± {turnos_estoc_std:3.1f} t  | "
        f"{recompensas_det:6.2f} ± {recompensas_det_std:5.2f} / {turnos_det:4.1f} ± {turnos_det_std:3.1f} t"
    )

    resultados["rotulos"].append(rotulo)
    resultados["recompensas_aleatorio"].append(recompensas_aleatorio)
    resultados["recompensas_aleatorio_std"].append(recompensas_aleatorio_std)
    resultados["turnos_aleatorio"].append(turnos_aleatorio)
    resultados["turnos_aleatorio_std"].append(turnos_aleatorio_std)
    resultados["recompensas_estoc"].append(recompensas_estoc)
    resultados["recompensas_estoc_std"].append(recompensas_estoc_std)
    resultados["turnos_estoc"].append(turnos_estoc)
    resultados["turnos_estoc_std"].append(turnos_estoc_std)
    resultados["recompensas_det"].append(recompensas_det)
    resultados["recompensas_det_std"].append(recompensas_det_std)
    resultados["turnos_det"].append(turnos_det)
    resultados["turnos_det_std"].append(turnos_det_std)

os.makedirs("graficos/etapa3", exist_ok=True)

# Gráfico 1: Curvas de Treinamento Multi-Seed (4 escalas sobrepostas)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
for _, rotulo, _, padrao_log, cor in experimentos:
    x, recompensas_media, recompensas_std, turnos_media, turnos_std, _ = carregar_curva_media_multiseed(padrao_log)
    plotar_curva_com_faixa(axes[0], x, recompensas_media, recompensas_std, label=rotulo, cor=cor)
    plotar_curva_com_faixa(axes[1], x, turnos_media, turnos_std, label=rotulo, cor=cor)

axes[0].set_title("Curva de Treino Multi-Seed (Etapa 3 — media_5) — Recompensa Acumulada")
axes[0].set_xlabel("Timesteps")
axes[0].set_ylabel("Recompensa Média (± DP)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].set_title("Curva de Treino Multi-Seed (Etapa 3 — media_5) — Duração da Sessão (Turnos)")
axes[1].set_xlabel("Timesteps")
axes[1].set_ylabel("Turnos por Episódio (± DP)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa3/grafico_treino_etapa3.png", dpi=150)

# Gráfico 2: Barras de Avaliação Multi-Seed nas 4 Escalas
x = np.arange(len(resultados["rotulos"]))
largura = 0.25

fig2, axes2 = plt.subplots(1, 2, figsize=(15, 5.5))

b0 = axes2[0].bar(
    x - largura, resultados["recompensas_aleatorio"], largura,
    yerr=resultados["recompensas_aleatorio_std"], capsize=3, label="Aleatório", color="tab:gray"
)
b1 = axes2[0].bar(
    x, resultados["recompensas_estoc"], largura,
    yerr=resultados["recompensas_estoc_std"], capsize=3, label="Estocástico", color="tab:blue"
)
b2 = axes2[0].bar(
    x + largura, resultados["recompensas_det"], largura,
    yerr=resultados["recompensas_det_std"], capsize=3, label="Determinístico", color="tab:green"
)
axes2[0].set_title("Avaliação Multi-Seed (Etapa 3) — Recompensa Acumulada por Escala")
axes2[0].set_xticks(x)
axes2[0].set_xticklabels(resultados["rotulos"], rotation=15, ha="right")
axes2[0].set_ylabel("Recompensa Média (± DP)")
axes2[0].bar_label(b0, fmt="%.1f", padding=3, fontsize=8)
axes2[0].bar_label(b1, fmt="%.1f", padding=3, fontsize=8)
axes2[0].bar_label(b2, fmt="%.1f", padding=3, fontsize=8)
axes2[0].margins(y=0.15)
axes2[0].set_ylim(bottom=0)
axes2[0].legend()
axes2[0].grid(axis="y", alpha=0.3)

b3 = axes2[1].bar(
    x - largura, resultados["turnos_aleatorio"], largura,
    yerr=resultados["turnos_aleatorio_std"], capsize=3, label="Aleatório", color="tab:gray"
)
b4 = axes2[1].bar(
    x, resultados["turnos_estoc"], largura,
    yerr=resultados["turnos_estoc_std"], capsize=3, label="Estocástico", color="tab:blue"
)
b5 = axes2[1].bar(
    x + largura, resultados["turnos_det"], largura,
    yerr=resultados["turnos_det_std"], capsize=3, label="Determinístico", color="tab:green"
)
axes2[1].set_title("Avaliação Multi-Seed (Etapa 3) — Duração Média da Sessão por Escala")
axes2[1].set_xticks(x)
axes2[1].set_xticklabels(resultados["rotulos"], rotation=15, ha="right")
axes2[1].set_ylabel("Turnos Médios (± DP)")
axes2[1].bar_label(b3, fmt="%.1f", padding=3, fontsize=8)
axes2[1].bar_label(b4, fmt="%.1f", padding=3, fontsize=8)
axes2[1].bar_label(b5, fmt="%.1f", padding=3, fontsize=8)
axes2[1].margins(y=0.15)
axes2[1].set_ylim(bottom=0)
axes2[1].legend()
axes2[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("graficos/etapa3/grafico_avaliacao_etapa3.png", dpi=150)
print("\nGráficos salvos em 'graficos/etapa3/'!")