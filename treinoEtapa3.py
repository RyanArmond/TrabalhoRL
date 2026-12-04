import os
import sys
import time
import random

sys.modules["tensorflow"] = None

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


# Tuplas para salvar o arquivo sem '/'
escalas = [
    ("1/2", "1_2"),
    ("1/5", "1_5"),
    ("1/10", "1_10"),
]

SEEDS = [7, 8, 9, 10, 11]

inicio_absoluto = time.time()

for escala, tag in escalas:
    os.makedirs(f"logs/Etapa3/{tag}", exist_ok=True)
    os.makedirs(f"modelos/Etapa3/{tag}", exist_ok=True)
    for seed in SEEDS:
        caminho_modelo = f"modelos/Etapa3/{tag}/mppo_media_5_{tag}_seed{seed}"
        caminho_log = f"logs/Etapa3/{tag}/mppo_media_5_{tag}_seed{seed}"

        if os.path.exists(f"{caminho_modelo}.zip"):
            print(f"[Pulando] {caminho_modelo}.zip já existe.")
            continue

        # Reinicia as seeds antes de cada treino para ter condições iguais
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        print(f"\n=== Treinando MaskablePPO | obs_mode='media_5' | escala='{escala}' | seed={seed} ===")
        inicio = time.time()

        env = KuaiEnv(obs_mode="media_5", escala=escala)
        print(f"Ambiente: {env.mat.shape[0]} usuarios x {env.mat.shape[1]} videos | Obs: {env.observation_space.shape}")

        env = Monitor(env, filename=caminho_log)
        env = ActionMasker(env, mask_fn)

        modelo = MaskablePPO(
            policy="MlpPolicy",
            env=env,
            seed=seed,
        )

        modelo.learn(total_timesteps=500000)
        modelo.save(caminho_modelo)

        print(f"Concluído em {time.time() - inicio:.1f}s -> {caminho_modelo}.zip")

print("\nTreinamento Multi-Seed da Etapa 3 concluído!")
print(f"Tempo Total: {time.time() - inicio_absoluto:.1f}s")