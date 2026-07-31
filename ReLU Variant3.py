import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Example training-loss curves
epochs = np.arange(0, 700, 10)
relu_loss = 0.7 + 0.0012 * epochs**0.8
leaky_relu_loss = 0.7 + 0.00115 * epochs**0.8
prelu_loss = 0.7 + 0.0011 * epochs**0.8

plt.figure(figsize=(8, 5))
plt.plot(epochs, relu_loss, label='ReLU', color='blue', linewidth=2)
plt.plot(epochs, leaky_relu_loss, label='Leaky ReLU', color='orange', linewidth=2)
plt.plot(epochs, prelu_loss, label='PReLU', color='green', linewidth=2)

plt.title('ReLU Variants Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Binary Cross-Entropy Loss')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

os.makedirs('outputs', exist_ok=True)
output_path = os.path.join('outputs', 'relu_variant_training_loss.png')
plt.savefig(output_path, dpi=180)
plt.close()

print(f'Training graph saved to: {output_path}')
