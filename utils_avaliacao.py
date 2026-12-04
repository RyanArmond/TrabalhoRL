import os
import random
import numpy as np
import pandas as pd
import torch

from stable_baselines3.common.evaluation import evaluate_policy
from sb3_contrib.common.maskable.evaluation import evaluate_policy as evaluate_maskable_policy

SEEDS = [7, 8, 9, 10, 11]


def carregar_curva_media_multiseed(padrao_log, seeds=SEEDS, max_timesteps=500000, n_pontos=500, janela=300):
    grade_x = np.linspace(0, max_timesteps, n_pontos)
    curvas_recompensas = []
    curvas_turnos = []

    for seed in seeds:
        caminho = padrao_log.format(seed=seed)
        if not os.path.exists(caminho):
            print(f"[Aviso] Log não encontrado (pulando): {caminho}")
            continue

        df = pd.read_csv(caminho, skiprows=1)
        timesteps = df["l"].cumsum().to_numpy()
        recompensas_suave = df["r"].rolling(janela, min_periods=1).mean().to_numpy()
        turnos_suave = df["l"].rolling(janela, min_periods=1).mean().to_numpy()

        # Projeta a curva irregular de cada seed na mesma grade fixa grade_x
        curvas_recompensas.append(np.interp(grade_x, timesteps, recompensas_suave))
        curvas_turnos.append(np.interp(grade_x, timesteps, turnos_suave))

    if len(curvas_recompensas) == 0:
        raise FileNotFoundError(f"Nenhum arquivo de log encontrado para o padrão: {padrao_log}")

    curvas_recompensas = np.array(curvas_recompensas)  # formato: (n_seeds, n_pontos)
    curvas_turnos = np.array(curvas_turnos)

    return (
        grade_x,
        np.mean(curvas_recompensas, axis=0),
        np.std(curvas_recompensas, axis=0),
        np.mean(curvas_turnos, axis=0),
        np.std(curvas_turnos, axis=0),
        len(curvas_recompensas),
    )


def plotar_curva_com_faixa(ax, x, media, desvio, label, cor):
    # Plota a curva média e a faixa sombreada (média ± desvio padrão).
    ax.plot(x, media, label=label, color=cor, linewidth=2)
    ax.fill_between(x, media - desvio, media + desvio, color=cor, alpha=0.2)


def avaliar_aleatorio_multiseed(env, seeds_avaliar=SEEDS, n_episodios=100):
    """
    Avalia o agente aleatório nas 5 seeds (n_episodes por seed) e retorna
    a média e o desvio padrão entre as seeds: (recompensa_media, recompensa_std, turnos_media, turnos_std).
    """
    medias_recompensas = []
    medias_turnos = []

    for seed in seeds_avaliar:
        random.seed(seed)
        env.action_space.seed(seed)

        recompensas, turnos = [], []
        for _ in range(n_episodios):
            obs, _ = env.reset()
            done = False
            while not done:
                acao = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(acao)
                done = terminated or truncated
            recompensas.append(info["cum_reward"])
            turnos.append(env.unwrapped.total_turn)

        medias_recompensas.append(np.mean(recompensas))
        medias_turnos.append(np.mean(turnos))

    return (
        float(np.mean(medias_recompensas)),
        float(np.std(medias_recompensas)),
        float(np.mean(medias_turnos)),
        float(np.std(medias_turnos)),
    )


def avaliar_modelo_multiseed(
    classe_modelo,
    padrao_modelo,
    env,
    seeds_treino=SEEDS,
    seeds_avaliar=SEEDS,
    deterministico=True,
    n_episodios=100,
    is_maskable=True,
):
    fn_avaliar = evaluate_maskable_policy if is_maskable else evaluate_policy
    medias_recompensas = []
    medias_turnos = []
    n_modelos = 0

    for seed_treino in seeds_treino:
        caminho = padrao_modelo.format(seed=seed_treino)
        if not os.path.exists(f"{caminho}.zip"):
            print(f"[Aviso] Modelo não encontrado (pulando): {caminho}.zip")
            continue

        modelo = classe_modelo.load(caminho, env=env)
        n_modelos += 1

        for seed_avaliar in seeds_avaliar:
            random.seed(seed_avaliar)
            torch.manual_seed(seed_avaliar)
            recompensas, turnos = fn_avaliar(
                modelo,
                env,
                n_eval_episodes=n_episodios,
                deterministic=deterministico,
                return_episode_rewards=True,
            )
            medias_recompensas.append(np.mean(recompensas))
            medias_turnos.append(np.mean(turnos))

    if n_modelos == 0:
        raise FileNotFoundError(f"Nenhum modelo encontrado para o padrão: {padrao_modelo}.zip")

    return (
        float(np.mean(medias_recompensas)),
        float(np.std(medias_recompensas)),
        float(np.mean(medias_turnos)),
        float(np.std(medias_turnos)),
        n_modelos,
    )