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

def mask_fn(env):
    return env.unwrapped.action_masks()

modos = ["ultimo", "ultimos_5", "media_5"]
SEEDS = [7, 8, 9, 10, 11]

inicio_absoluto = time.time()

for modo in modos:
    os.makedirs(f"logs/Etapa2/{modo.capitalize()}", exist_ok=True)
    os.makedirs(f"modelos/Etapa2/{modo.capitalize()}", exist_ok=True)
    for seed in SEEDS:
        caminho_modelo = f"modelos/Etapa2/{modo.capitalize()}/mppo_{modo}_seed{seed}"
        if os.path.exists(f"{caminho_modelo}.zip"):
            print(f"[Pulando] {caminho_modelo}.zip já existe.")
            continue

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        print(f"\n=== Treinando MaskablePPO | obs_mode='{modo}' | seed={seed} ===")
        inicio = time.time()

        env = KuaiEnv(obs_mode=modo)
        env = Monitor(env, filename=f"logs/Etapa2/{modo.capitalize()}/mppo_{modo}_seed{seed}")
        env = ActionMasker(env, mask_fn)

        modelo = MaskablePPO(policy="MlpPolicy", env=env, seed=seed)
        modelo.learn(total_timesteps=500000)
        modelo.save(caminho_modelo)
        print(f"Concluído em {time.time() - inicio:.1f}s -> {caminho_modelo}.zip")

print("\nTreinamento Multi-Seed da Etapa 2 concluído!")
print(f"Tempo Total: {time.time() - inicio_absoluto:.1f}s")