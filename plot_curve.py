"""Plot the grokking curve (train/val accuracy vs epoch) from results/log.csv."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

epochs, train_acc, val_acc = [], [], []
with open("results/log.csv") as f:
    for row in csv.DictReader(f):
        epochs.append(int(row["epoch"]))
        train_acc.append(float(row["train_acc"]))
        val_acc.append(float(row["val_acc"]))

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.plot(epochs, train_acc, label="train accuracy", color="#1f77b4", linewidth=2)
ax.plot(epochs, val_acc, label="val accuracy", color="#d62728", linewidth=2)

# Shade the "memorized but not generalizing" window we picked for Phase 2
ax.axvspan(1000, 11000, color="gray", alpha=0.12,
           label="memorized, not yet generalizing\n(Phase 2 checkpoint window)")
ax.axvline(8000, color="gray", linestyle="--", linewidth=1)
ax.annotate("checkpoint used\nin Phase 2 (ep 8000)", xy=(8000, 0.26),
            xytext=(8000, 0.5), fontsize=8, ha="center",
            arrowprops=dict(arrowstyle="->", color="gray"))

ax.set_xlabel("epoch")
ax.set_ylabel("accuracy")
ax.set_title("Grokking on modular addition (mod 113), 1-layer transformer")
ax.set_ylim(-0.02, 1.05)
ax.legend(loc="center right", fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("results/grokking_curve.png")
print("Saved results/grokking_curve.png")
