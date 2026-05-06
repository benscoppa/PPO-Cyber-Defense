import gymnasium as gym
from gymnasium import spaces
import numpy as np

from cyber_defense_env import CyberDefenseEnv


class DefenderTrainingEnv(gym.Env):

    def __init__(self, num_hosts=7, max_steps=200, attacker_model=None):
        super().__init__()

        self.base_env = CyberDefenseEnv(num_hosts=num_hosts, max_steps=max_steps)
        self.attacker_model = attacker_model

        self.observation_space = self.base_env.observation_space
        self.action_space = self.base_env.action_space

    def reset(self, seed=None, options=None):
        obs, info = self.base_env.reset(seed=seed, options=options)
        return obs, info

    def step(self, defender_action):
        self.base_env.step_count += 1
        old_compromised_count = np.sum(self.base_env.compromised)

        reward = 0.0
        reward += self.base_env._apply_defender_action(int(defender_action))

        # attacker
        if self.attacker_model is None:
            # rule based attacker
            self.base_env._attacker_step()
        else:
            # frozen learned attacker
            attacker_obs = self.base_env._get_attacker_obs()
            attacker_action, _ = self.attacker_model.predict(
                attacker_obs,
                deterministic=True,
            )
            self.base_env._apply_attacker_action(int(attacker_action))

        new_compromised_count = np.sum(self.base_env.compromised)

        # defender rewards
        if new_compromised_count > old_compromised_count:
            reward -= 10.0 * (new_compromised_count - old_compromised_count)
        elif new_compromised_count < old_compromised_count:
            reward += 10.0 * (old_compromised_count - new_compromised_count)

        # negative reward for host that remain compromised
        reward -= 1.0 * new_compromised_count

        # penalty for isolating nodes that are not compromised
        uncompromised_isolated_count = np.sum(
            (self.base_env.isolated == 1) & (self.base_env.compromised == 0)
        )
        reward -= 1.0 * uncompromised_isolated_count

        # extra penalty for leaving sensitive data host isolated if uncompromised
        if self.base_env.isolated[self.base_env.sensitive_host] == 1 and self.base_env.compromised[self.base_env.sensitive_host] == 0:
            reward -= 3.0

        # large negative reward if sensitive data is exfiltrated
        if self.base_env.data_exfiltrated:
            reward -= 100.0

        # action cost
        reward -= 0.2

        terminated = self.base_env.data_exfiltrated
        truncated = self.base_env.step_count >= self.base_env.max_steps

        info = {
            "compromised_hosts": int(new_compromised_count),
            "data_exfiltrated": self.base_env.data_exfiltrated,
        }

        return self.base_env._get_obs(), float(reward), terminated, truncated, info


class AttackerTrainingEnv(gym.Env):

    def __init__(self, num_hosts=7, max_steps=200, defender_model=None):
        super().__init__()

        self.base_env = CyberDefenseEnv(num_hosts=num_hosts, max_steps=max_steps)
        self.defender_model = defender_model

        # attacker observation space
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.base_env.num_hosts * self.base_env.features_per_host,),
            dtype=np.float32,
        )

        # do nothing
        # attack host (1-n)
        # attempt to exfiltrate (n+1)
        self.action_space = spaces.Discrete(self.base_env.num_hosts + 2)

    def reset(self, seed=None, options=None):
        obs, info = self.base_env.reset(seed=seed, options=options)
        return self.base_env._get_attacker_obs(), info

    def step(self, attacker_action):
        self.base_env.step_count += 1

        reward = 0.0

        # frozen defender
        if self.defender_model is not None:
            defender_obs = self.base_env._get_obs()
            defender_action, _ = self.defender_model.predict(
                defender_obs,
                deterministic=True,
            )
            self.base_env._apply_defender_action(int(defender_action))

        # attacker
        reward += self.base_env._apply_attacker_action(int(attacker_action))
        compromised_count = np.sum(self.base_env.compromised)

        # reward for compromised nodes
        reward += 0.5 * compromised_count

        # action cost
        reward -= 0.2

        terminated = self.base_env.data_exfiltrated
        truncated = self.base_env.step_count >= self.base_env.max_steps

        info = {
            "compromised_hosts": int(compromised_count),
            "data_exfiltrated": self.base_env.data_exfiltrated,
        }

        return self.base_env._get_attacker_obs(), float(reward), terminated, truncated, info