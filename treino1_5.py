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

random.seed(7)
np.random.seed(7)
torch.manual_seed(7)

os.makedirs("logs", exist_ok=True)
os.makedirs("modelos", exist_ok=True)

# Função que pega as ações válidas, ActionMasker chama
def mask_fn(env):
    return env.unwrapped.action_masks()

# Ambiente com Wrapper Monitor e Wrapper ActionMasker
env = KuaiEnv()
env = Monitor(env, filename="logs/maskable_ppo")
env = ActionMasker(env, mask_fn)

# Instanciar e Treinar
modelo_mppo = MaskablePPO(
    policy="MlpPolicy",
    env=env,
    seed=7,
)

print("Treinando MaskablePPO...")
inicio = time.time()

modelo_mppo.learn(total_timesteps=500000)
modelo_mppo.save("modelos/maskable_ppo")

duracao = time.time() - inicio

print(f"Concluído em {duracao:.1f}s")
print("Treinamento do MaskablePPO concluído e modelo salvo!")