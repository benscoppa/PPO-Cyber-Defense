import csv
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback


class EpisodeRewardLogger(BaseCallback):
    def __init__(self, log_path, verbose=0):
        super().__init__(verbose)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(exist_ok=True)

        self.episode_rewards = []
        self.current_episode_reward = 0.0
        self.episode_num = 0

        with open(self.log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "timestep", "episode_reward"])

    def _on_step(self):
        reward = float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])

        self.current_episode_reward += reward

        if done:
            self.episode_num += 1

            with open(self.log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.episode_num,
                    self.num_timesteps,
                    self.current_episode_reward,
                ])

            self.current_episode_reward = 0.0

        return True