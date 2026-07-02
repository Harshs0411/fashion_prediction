# 🧠 Neural Network from Scratch | Fashion MNIST Classification

A complete implementation of a feedforward neural network from scratch using **NumPy**. This project demonstrates the fundamentals of deep learning by implementing every major component manually, including forward propagation, backpropagation, custom activation functions, loss computation, Adam optimization, dropout regularization, L2 regularization, and early stopping.

The model is trained on the **Fashion-MNIST** dataset to classify images into 10 clothing categories.

---

## 🚀 Features

- Neural Network implemented completely from scratch
- Custom Dense Layer
- ReLU Activation
- Softmax Activation
- Categorical Cross-Entropy Loss
- Backpropagation
- Adam Optimizer
- Dropout Regularization
- L2 Regularization
- Learning Rate Decay
- Early Stopping
- Validation Split
- Training & Validation Accuracy Graphs
- Fashion-MNIST Classification

---

## 🛠️ Technologies Used

- Python
- NumPy
- TensorFlow (Dataset Only)
- Matplotlib

---

## 📂 Project Structure

```text
fashion-mnist-neural-network/
│── neural_network.ipynb
│── README.md
│── requirements.txt
```

---

## 📥 Installation

Clone the repository

```bash
git clone https://github.com/Harshs0411/fashion-mnist-neural-network.git
```

Move into the project

```bash
cd fashion-mnist-neural-network
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

Open the notebook

```bash
jupyter notebook neural_network.ipynb
```

or

```bash
jupyter lab
```

---

## 🧠 Neural Network Architecture

Input Layer

```
784 neurons
```

↓

Hidden Layer 1

```
128 neurons
ReLU
Dropout (0.1)
```

↓

Hidden Layer 2

```
64 neurons
ReLU
Dropout (0.1)
```

↓

Output Layer

```
10 neurons
Softmax
```

---

## 📈 Training Features

- Xavier Weight Initialization
- Mini-Batch Gradient Descent
- Adam Optimizer
- Learning Rate Decay
- Gradient Clipping
- Dropout Regularization
- L2 Weight Regularization
- Early Stopping
- Validation Monitoring

---

## 📊 Dataset

The project uses the **Fashion-MNIST** dataset containing **70,000 grayscale images** of clothing items belonging to **10 classes**.

---

## 🎯 Results

The model is capable of learning image classification without relying on deep learning frameworks for neural network implementation.

It demonstrates how neural networks work internally by manually implementing every important mathematical operation.

---

## 🔮 Future Improvements

- Batch Normalization
- Momentum Optimizer
- CNN Implementation
- Model Saving & Loading
- Confusion Matrix
- Precision & Recall
- TensorBoard Support

---

## 👨‍💻 Author

**Harsh Singhal**

GitHub: https://github.com/Harshs0411