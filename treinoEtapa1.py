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
os.makedirs("logs/Etapa1/DQN", exist_ok=True)
os.makedirs("logs/Etapa1/PPO", exist_ok=True)
os.makedirs("modelos/Etapa1/DQN", exist_ok=True)
os.makedirs("modelos/Etapa1/PPO", exist_ok=True)

SEEDS = [7, 8, 9, 10, 11]

inicio_absoluto = time.time()

for seed in SEEDS:

    # Treinamento DQN
    
    caminho_dqn = f"modelos/Etapa1/DQN/dqn_seed{seed}"

    if os.path.exists(f"{caminho_dqn}.zip"):
        print(f"[Pulando] {caminho_dqn}.zip já existe.")
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        print(f"\n=== Treinando DQN | seed={seed} ===")
        inicio = time.time()
        env_dqn = Monitor(KuaiEnv(), filename=f"logs/Etapa1/DQN/dqn_seed{seed}")
        modelo_dqn = DQN(policy="MlpPolicy", env=env_dqn, seed=seed)
        modelo_dqn.learn(total_timesteps=500000)
        modelo_dqn.save(caminho_dqn)

        print(f"DQN seed={seed} concluído em {time.time() - inicio:.1f}s")


    # Treinamento PPO

    caminho_ppo = f"modelos/Etapa1/PPO/ppo_seed{seed}"
    if os.path.exists(f"{caminho_ppo}.zip"):
        print(f"[Pulando] {caminho_ppo}.zip já existe.")
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        print(f"\n=== Treinando PPO | seed={seed} ===")
        inicio = time.time()
        env_ppo = Monitor(KuaiEnv(), filename=f"logs/Etapa1/PPO/ppo_seed{seed}")
        modelo_ppo = PPO(policy="MlpPolicy", env=env_ppo, seed=seed)
        modelo_ppo.learn(total_timesteps=500000)
        modelo_ppo.save(caminho_ppo)
        print(f"PPO seed={seed} concluído em {time.time() - inicio:.1f}s")
    
print("\nTreinamento Multi-Seed da Etapa 1 concluído!")
print(f"Tempo Total: {time.time() - inicio_absoluto:.1f}s")