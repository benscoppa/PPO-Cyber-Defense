from cyber_defense_env import CyberDefenseEnv


env = CyberDefenseEnv(num_hosts=7, max_steps=20)

obs, info = env.reset(seed=6474)

print("Initial observation:")
print(obs)
print("Observation shape:", obs.shape)

for step in range(20):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    print(f"\nStep {step + 1}")
    print("Action:", action)
    print("Reward:", reward)
    print("Info:", info)

    if terminated or truncated:
        print("Episode ended.")
        break