import pandas as pd
import matplotlib.pyplot as plt


def plot_curve(csv_path, label, window=20):
    df = pd.read_csv(csv_path)

    df["rolling_reward"] = (
        df["episode_reward"]
        .rolling(window=window, min_periods=1)
        .mean()
    )

    plt.plot(df["episode"], df["rolling_reward"], label=label)


def main():
    plt.figure(figsize=(10, 5))
    plot_curve("logs/defender_round_1.csv", "Defender Round 1")
    plot_curve("logs/defender_round_2.csv", "Defender Round 2")
    plot_curve("logs/defender_round_3.csv", "Defender Round 3")
    plt.title("Defender Training Reward Over Time")
    plt.xlabel("Episode")
    plt.ylabel("Rolling Mean Episode Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig("defender_training_curve.png", dpi=300)
    plt.show()

    plt.figure(figsize=(10, 5))
    plot_curve("logs/attacker_round_1.csv", "Attacker Round 1")
    plot_curve("logs/attacker_round_2.csv", "Attacker Round 2")
    plt.title("Attacker Training Reward Over Time")
    plt.xlabel("Episode")
    plt.ylabel("Rolling Mean Episode Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig("attacker_training_curve.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()