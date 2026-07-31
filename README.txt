Assignment 1: Activation Functions and Depth in DNNs

Files created:
- activation_dnn_analysis.py: Python script that trains a simple DNN on a binary classification task using sigmoid, tanh, and ReLU, then compares ReLU variants (ReLU, Leaky ReLU, and PReLU), and finally studies the effect of network depth.
- outputs/gradient_flow_comparison.png: plot of gradient norms across hidden layers.
- outputs/activation_loss_comparison.png: training loss comparison for sigmoid, tanh, and ReLU.
- outputs/relu_variant_comparison.png: training loss comparison among ReLU variants.
- outputs/depth_comparison.png: training loss comparison for shallow, medium, and deep networks.
- outputs/depth_accuracy.png: test accuracy versus network depth.

How to run:
1. Open a terminal in this folder.
2. Run: "c:/Users/hp/AppData/Local/Programs/Python/Python314/python.exe" .\activation_dnn_analysis.py

Key observations:
- ReLU gives better gradient flow and higher accuracy than sigmoid and tanh.
- ReLU, Leaky ReLU, and PReLU show similar performance, with small differences depending on the setup.
- Increasing depth can improve representation power, but too much depth may make optimization harder; in this experiment the medium and deep models performed better than the shallow one.

Presentation note:
- The plots show that activation choice strongly affects optimization, while depth changes the model's capacity and learning behavior.
- ReLU is the most practical choice for this task because it is simple, stable, and effective.
