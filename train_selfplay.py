from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from selfplay_wrappers import DefenderTrainingEnv, AttackerTrainingEnv
from training_logger import EpisodeRewardLogger


NUM_HOSTS = 7
MAX_STEPS = 200

TIMESTEPS_PER_ROUND = 100_000

N_STEPS = 2048
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
GAMMA = 0.99

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def make_ppo(env):
    return PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
    )


def train_defender(round_num, attacker_model=None):
    print(f"\n==============================")
    print(f"Training DEFENDER round {round_num}")
    print(f"==============================\n")

    env = DefenderTrainingEnv(
        num_hosts=NUM_HOSTS,
        max_steps=MAX_STEPS,
        attacker_model=attacker_model,
    )

    check_env(env, warn=True)
    model = make_ppo(env)

    callback = EpisodeRewardLogger(
        log_path=f"logs/defender_round_{round_num}.csv"
    )

    model.learn(
        total_timesteps=TIMESTEPS_PER_ROUND,
        callback=callback
    )

    save_path = MODEL_DIR / f"defender_round_{round_num}"
    model.save(save_path)
    print(f"Saved defender round {round_num} to {save_path}.zip")

    return model


def train_attacker(round_num, defender_model):
    print(f"\n==============================")
    print(f"Training ATTACKER round {round_num}")
    print(f"==============================\n")

    env = AttackerTrainingEnv(
        num_hosts=NUM_HOSTS,
        max_steps=MAX_STEPS,
        defender_model=defender_model,
    )

    check_env(env, warn=True)
    model = make_ppo(env)

    callback = EpisodeRewardLogger(
        log_path=f"logs/attacker_round_{round_num}.csv"
    )

    model.learn(
        total_timesteps=TIMESTEPS_PER_ROUND,
        callback=callback
    )

    save_path = MODEL_DIR / f"attacker_round_{round_num}"
    model.save(save_path)
    print(f"Saved attacker round {round_num} to {save_path}.zip")

    return model


def main():
    # defender against rule base attacker
    defender = train_defender(
        round_num=1,
        attacker_model=None,
    )

    # attacker against frozen defender
    attacker = train_attacker(
        round_num=1,
        defender_model=defender,
    )

    # defender against frozen learned attacker
    defender = train_defender(
        round_num=2,
        attacker_model=attacker,
    )

    # attacker against new frozen defender
    attacker = train_attacker(
        round_num=2,
        defender_model=defender,
    )

    # defender agaisnt new frozen attacker
    defender = train_defender(
        round_num=3,
        attacker_model=attacker,
    )

    defender.save(MODEL_DIR / "defender_selfplay_final")
    attacker.save(MODEL_DIR / "attacker_selfplay_final")

    print("\nSelf-play training complete.")
    print("Final defender saved to models/defender_selfplay_final.zip")
    print("Final attacker saved to models/attacker_selfplay_final.zip")


if __name__ == "__main__":
    main()