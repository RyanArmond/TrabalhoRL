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

for escala, tag in escalas:
    caminho_modelo = f"modelos/mppo_media_5_{tag}"
    caminho_log = f"logs/mppo_media_5_{tag}"

    # Reinicia as seeds antes de cada treino para ter condições iguais
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)

    print(f"\n=== Treinando MaskablePPO | obs_mode='media_5' | escala='{escala}' ===")
    inicio = time.time()

    env = KuaiEnv(obs_mode="media_5", escala=escala)
    print(f"Ambiente: {env.mat.shape[0]} usuarios x {env.mat.shape[1]} videos | Obs: {env.observation_space.shape}")

    env = Monitor(env, filename=caminho_log)
    env = ActionMasker(env, mask_fn)

    modelo = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        seed=7,
    )

    modelo.learn(total_timesteps=500000)
    modelo.save(caminho_modelo)

    duracao = time.time() - inicio
    print(f"Concluído em {duracao:.1f}s -> salvo em {caminho_modelo}.zip")

print("\nTodos os 3 modelos da Etapa 3 foram treinados e salvos")