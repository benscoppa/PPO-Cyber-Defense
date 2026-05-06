from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from cyber_defense_env import CyberDefenseEnv


def main():
    env = CyberDefenseEnv(num_hosts=10, max_steps=150)

    check_env(env, warn=True)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=1536,
        batch_size=64,
        gamma=0.99,
    )

    model.learn(total_timesteps=100_000)
    model.save("models/ppo_cyber_defender")


if __name__ == "__main__":
    main()