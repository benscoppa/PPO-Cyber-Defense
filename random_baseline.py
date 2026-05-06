from cyber_defense_env import CyberDefenseEnv
import numpy as np


env = CyberDefenseEnv(num_hosts=7, max_steps=200)

episodes = 100
rewards = []
lengths = []
exfil_count = 0

for ep in range(episodes):
    obs, info = env.reset(seed=ep)
    total_reward = 0
    steps = 0

    for _ in range(env.max_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

        if terminated or truncated:
            break

    rewards.append(total_reward)
    lengths.append(steps)

    if info["data_exfiltrated"]:
        exfil_count += 1

print("Random mean reward:", np.mean(rewards))
print("Random mean length:", np.mean(lengths))
print("Random exfil rate:", exfil_count / episodes)