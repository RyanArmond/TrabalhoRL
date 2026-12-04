import os
import sys
import time
sys.modules["tensorflow"] = None

import random
import numpy as np
import torch

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from src.core.envs.KuaiRec.KuaiEnv import KuaiEnv

os.makedirs("logs", exist_ok=True)
os.makedirs("modelos", exist_ok=True)
os.makedirs("logs/Etapa1_5", exist_ok=True)
os.makedirs("modelos/Etapa1_5", exist_ok=True)

# Função que pega as ações válidas, ActionMasker chama
def mask_fn(env):
    return env.unwrapped.action_masks()

SEEDS = [7, 8, 9, 10, 11]

inicio_absoluto = time.time()

for seed in SEEDS:
    caminho_modelo = f"modelos/Etapa1_5/maskable_ppo_seed{seed}"
    if os.path.exists(f"{caminho_modelo}.zip"):
        print(f"[Pulando] {caminho_modelo}.zip já existe.")
        continue

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print(f"\n=== Treinando MaskablePPO (original) | seed={seed} ===")
    inicio = time.time()
    env = KuaiEnv()
    env = Monitor(env, filename=f"logs/Etapa1_5/maskable_ppo_seed{seed}")
    env = ActionMasker(env, mask_fn)

    modelo_mppo = MaskablePPO(policy="MlpPolicy", env=env, seed=seed)
    modelo_mppo.learn(total_timesteps=500000)
    modelo_mppo.save(caminho_modelo)
    print(f"MaskablePPO seed={seed} concluído em {time.time() - inicio:.1f}s")

print("\nTreinamento Multi-Seed da Etapa 1.5 concluído!")
print(f"Tempo Total: {time.time() - inicio_absoluto:.1f}s")