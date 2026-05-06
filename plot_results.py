import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from cyber_defense_env import CyberDefenseEnv
from selfplay_wrappers import DefenderTrainingEnv


NUM_HOSTS = 7
MAX_STEPS = 200
EPISODES = 100


DEFENDERS = {
    "D1": "models/defender_round_1",
    "D2": "models/defender_round_2",
    "D3": "models/defender_round_3",
}

LEARNED_ATTACKERS = {
    "A1": "models/attacker_round_1",
    "A2": "models/attacker_round_2",
}


def evaluate_rule_based(defender_path, label):
    defender = PPO.load(defender_path)
    env = CyberDefenseEnv(num_hosts=NUM_HOSTS, max_steps=MAX_STEPS)

    rewards = []
    lengths = []
    exfil_count = 0
    final_compromised = []

    for ep in range(EPISODES):
        obs, info = env.reset(seed=ep)

        total_reward = 0.0
        steps = 0

        for _ in range(MAX_STEPS):
            defender_action, _ = defender.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(defender_action)

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        rewards.append(total_reward)
        lengths.append(steps)
        final_compromised.append(info["compromised_hosts"])

        if info["data_exfiltrated"]:
            exfil_count += 1

    return {
        "label": label,
        "defender": label.split(" vs ")[0],
        "attacker": "Rule-Based",
        "mean_reward": np.mean(rewards),
        "mean_length": np.mean(lengths),
        "exfil_rate": exfil_count / EPISODES,
        "final_compromised": np.mean(final_compromised),
    }


def evaluate_learned_attacker(defender_path, attacker_path, defender_label, attacker_label):
    defender = PPO.load(defender_path)
    attacker = PPO.load(attacker_path)

    env = DefenderTrainingEnv(
        num_hosts=NUM_HOSTS,
        max_steps=MAX_STEPS,
        attacker_model=attacker,
    )

    rewards = []
    lengths = []
    exfil_count = 0
    final_compromised = []

    for ep in range(EPISODES):
        obs, info = env.reset(seed=ep)

        total_reward = 0.0
        steps = 0

        for _ in range(MAX_STEPS):
            defender_action, _ = defender.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(defender_action)

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        rewards.append(total_reward)
        lengths.append(steps)
        final_compromised.append(info["compromised_hosts"])

        if info["data_exfiltrated"]:
            exfil_count += 1

    return {
        "label": f"{defender_label} vs {attacker_label}",
        "defender": defender_label,
        "attacker": attacker_label,
        "mean_reward": np.mean(rewards),
        "mean_length": np.mean(lengths),
        "exfil_rate": exfil_count / EPISODES,
        "final_compromised": np.mean(final_compromised),
    }


def collect_results():
    results = []

    # defenders vs rule based
    for defender_label, defender_path in DEFENDERS.items():
        results.append(
            evaluate_rule_based(
                defender_path=defender_path,
                label=f"{defender_label} vs Rule-Based",
            )
        )

    # defenders vs learned attackers
    for defender_label, defender_path in DEFENDERS.items():
        for attacker_label, attacker_path in LEARNED_ATTACKERS.items():
            results.append(
                evaluate_learned_attacker(
                    defender_path=defender_path,
                    attacker_path=attacker_path,
                    defender_label=defender_label,
                    attacker_label=attacker_label,
                )
            )

    return results


def plot_simple_bar(results, metric, title, ylabel, filename):
    labels = [r["label"] for r in results]
    values = [r[metric] for r in results]

    plt.figure(figsize=(12, 5))
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()


def plot_grouped_by_defender(results, metric, title, ylabel, filename):
    defender_labels = list(DEFENDERS.keys())
    attacker_labels = ["Rule-Based"] + list(LEARNED_ATTACKERS.keys())

    values_by_attacker = {}

    for attacker in attacker_labels:
        values = []
        for defender in defender_labels:
            match = next(
                r for r in results
                if r["defender"] == defender and r["attacker"] == attacker
            )
            values.append(match[metric])

        values_by_attacker[attacker] = values

    x = np.arange(len(defender_labels))
    width = 0.25

    plt.figure(figsize=(10, 5))

    for i, attacker in enumerate(attacker_labels):
        offset = (i - 1) * width
        plt.bar(x + offset, values_by_attacker[attacker], width, label=attacker)

    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Defender")
    plt.xticks(x, defender_labels)
    plt.legend(title="Attacker")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()


def main():
    results = collect_results()

    print("\nEvaluation Results:")
    for r in results:
        print(r)

    plot_simple_bar(
        results,
        metric="mean_reward",
        title="Mean Evaluation Reward Across Matchups",
        ylabel="Reward",
        filename="all_matchups_mean_reward.png",
    )

    plot_simple_bar(
        results,
        metric="exfil_rate",
        title="Data Exfiltration Rate Across Matchups",
        ylabel="Exfiltration Rate",
        filename="all_matchups_exfiltration_rate.png",
    )

    plot_simple_bar(
        results,
        metric="final_compromised",
        title="Mean Final Compromised Hosts Across Matchups",
        ylabel="Hosts",
        filename="all_matchups_final_compromised.png",
    )

    plot_grouped_by_defender(
        results,
        metric="mean_reward",
        title="Mean Evaluation Reward by Defender and Attacker",
        ylabel="Reward",
        filename="grouped_mean_reward.png",
    )

    plot_grouped_by_defender(
        results,
        metric="exfil_rate",
        title="Exfiltration Rate by Defender and Attacker",
        ylabel="Exfiltration Rate",
        filename="grouped_exfiltration_rate.png",
    )

    plot_grouped_by_defender(
        results,
        metric="final_compromised",
        title="Final Compromised Hosts by Defender and Attacker",
        ylabel="Hosts",
        filename="grouped_final_compromised.png",
    )


if __name__ == "__main__":
    main()