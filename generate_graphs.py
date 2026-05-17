from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / "model" / "weights" / "loss_history.csv"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

df = pd.read_csv(HISTORY)

plt.figure(figsize=(8, 5))
for model_name, group in df.groupby("model"):
    plt.plot(group["epoch"], group["train_loss"], marker="o", label=model_name)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Loss Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIGURES / "training_loss.png", dpi=200)
plt.close()

plt.figure(figsize=(8, 5))
for model_name, group in df.groupby("model"):
    plt.plot(group["epoch"], group["val_loss"], marker="o", label=model_name)
plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("Validation Loss Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIGURES / "validation_loss.png", dpi=200)
plt.close()

print(f"Saved graphs to {FIGURES}")
