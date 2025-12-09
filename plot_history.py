import numpy as np
import matplotlib.pyplot as plt

# 1. Load history
history_dict = np.load("training_history.npy", allow_pickle=True).item()

acc = history_dict.get("accuracy", [])
val_acc = history_dict.get("val_accuracy", [])
loss = history_dict.get("loss", [])
val_loss = history_dict.get("val_loss", [])

epochs = range(1, len(acc) + 1)

# 2. Plot Accuracy
plt.figure()
plt.plot(epochs, acc, label="Training Accuracy")
plt.plot(epochs, val_acc, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("accuracy_curve.png", dpi=300)
print("Saved accuracy plot as accuracy_curve.png")

# 3. Plot Loss
plt.figure()
plt.plot(epochs, loss, label="Training Loss")
plt.plot(epochs, val_loss, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.savefig("loss_curve.png", dpi=300)
print("Saved loss plot as loss_curve.png")

