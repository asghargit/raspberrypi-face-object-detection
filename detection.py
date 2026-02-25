import pandas as pd
import matplotlib.pyplot as plt


def main(csv_path="detections_22s_outdoor.csv"):
    df = pd.read_csv(csv_path)

    # 1) Confidence over time for each label
    plt.figure(figsize=(10, 5))
    for label, group in df.groupby("label"):
        plt.plot(group["time"], group["confidence"], marker="o", linestyle="-", label=label)
    plt.xlabel("Time (s)")
    plt.ylabel("Confidence")
    plt.title("Confidence over time for each face/object")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plot_confidence_over_time_outdoor.png", dpi=200)
    plt.close()

    # 2) Presence (0/1) over time per label (who is in the scene)
    df["present"] = (df["confidence"] > 0.5).astype(int)

    plt.figure(figsize=(10, 5))
    labels = sorted(df["label"].unique())
    for i, label in enumerate(labels):
        g = df[df["label"] == label]
        plt.step(g["time"], g["present"] + i, where="post", label=label)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Time (s)")
    plt.ylabel("Presence (offset per label)")
    plt.title("Who/what is present over time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plot_presence_over_time_outdoor.png", dpi=200)
    plt.close()

    print("Saved: plot_confidence_over_time.png, plot_presence_over_time.png")


if __name__ == "__main__":
    main()
