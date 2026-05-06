from stable_baselines3 import PPO
from cyber_defense_env import CyberDefenseEnv


env = CyberDefenseEnv(num_hosts=5, max_steps=100)
model = PPO.load("models/ppo_cyber_defender")

episodes = 10

for ep in range(episodes):
    obs, info = env.reset(seed=ep)

    total_reward = 0
    steps = 0

    print(f"\nEpisode {ep + 1}")

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

        if hasattr(env, "describe_action"):
            print(f"Step {steps}: {env.describe_action(int(action))}, reward={reward:.2f}, info={info}")
        else:
            print(f"Step {steps}: action={action}, reward={reward:.2f}, info={info}")

        if terminated or truncated:
            break

    print(f"Total reward: {total_reward:.2f}")
    print(f"Steps survived: {steps}")
    print(f"Final info: {info}")