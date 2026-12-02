import os
import sys
import time
sys.modules["tensorflow"] = None

import random
import numpy as np
import torch

from src.core.envs.KuaiRec.KuaiEnv import KuaiEnv
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

os.makedirs("logs", exist_ok=True)
os.makedirs("modelos", exist_ok=True)


# Treinamento DQN

random.seed(7)
np.random.seed(7)
torch.manual_seed(7)

env_dqn = Monitor(KuaiEnv(), filename="logs/dqn")

modelo_dqn = DQN(
    policy="MlpPolicy",
    env=env_dqn,
    seed=7,
)

print("Treinando DQN...")
inicio = time.time()

modelo_dqn.learn(total_timesteps=500000)
modelo_dqn.save("modelos/dqn")

duracao = time.time() - inicio

print(f"Concluído em {duracao:.1f}s")


# Treinamento PPO

random.seed(7)
np.random.seed(7)
torch.manual_seed(7)

env_ppo = Monitor(KuaiEnv(), filename="logs/ppo")

modelo_ppo = PPO(
    policy="MlpPolicy",
    env=env_ppo,
    seed=7,
)

print("Treinando PPO...")
inicio = time.time()

modelo_ppo.learn(total_timesteps=500000)
modelo_ppo.save("modelos/ppo")

duracao = time.time() - inicio

print(f"Concluído em {duracao:.1f}s")
print("Treinamento concluído e modelos salvos")