# Wine Classification using Quantum Neural Networks (QNN)

A Quantum Machine Learning (QML) project implementing and comparing variational Quantum Neural Network classifiers—**EstimatorQNN** and **SamplerQNN**—using **Qiskit Machine Learning** for binary wine classification.

---

## 📌 Project Overview

This project explores parameterized quantum circuits as binary classifiers on wine data:
1. **Data Preprocessing & Dimensionality Reduction:**
   - Standardizes features using `StandardScaler`.
   - Reduces feature dimensionality to **2 principal components** via `PCA(n_components=2)` to map onto a **2-qubit** quantum circuit.
   - Scales features to the `[-1, 1]` range using `MinMaxScaler((-1, 1))`.
   - Reformulates target labels into a binary classification task (`{-1, +1}` for `EstimatorQNN` and `{0, 1}` for `SamplerQNN`).
2. **Quantum Circuit Architecture (`QNNCircuit`):**
   - **Feature Map:** `ZZFeatureMap` (2 qubits) for quantum data encoding.
   - **Ansatz:** `RealAmplitudes` (`reps=1` for `SamplerQNN`) as the variational trainable circuit.
   - **Optimizer:** Gradient-free `COBYLA` optimizer with live objective-function convergence tracking.

---

## 📊 Model Comparison & Results

| Model | Quantum Primitive | Output Mapping | Optimizer Iterations | Training Accuracy |
| :--- | :--- | :--- | :---: | :---: |
| **EstimatorQNN** | Expectation value (`[-1, +1]`) | Sign of expectation value | 60 (`COBYLA`) | **79.70%** (`0.797`) |
| **SamplerQNN** | Quasi-probability distribution | Bitstring parity (`count('1') % 2`) | 30 (`COBYLA`) | **75.94%** (`0.759`) |

---

## 📂 Repository Structure

```text
Wine-Classification-using-Quantum/
├── Code_Report.ipynb     # Main Jupyter Notebook with preprocessing, QNN training & plots
├── WineQT.csv            # Wine quality dataset (11 physicochemical features + quality score)
├── requirements.txt      # Python & Qiskit dependencies
└── README.md             # Project documentation
```

*(Note: The current notebook loads `sklearn.datasets.load_wine()` directly for the 2-qubit binary classification benchmark, while `WineQT.csv` is included in the repository for extended physicochemical wine quality experiments.)*

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com
cd Wine-Classification-using-Quantum
```

### 2. Install Dependencies
It is recommended to use a virtual environment or Conda environment with **Qiskit `< 1.0`**:
```bash
pip install -r requirements.txt
```

### 3. Run the Notebook
Launch JupyterLab or Jupyter Notebook and open `Code_Report.ipynb`:
```bash
jupyter lab Code_Report.ipynb
```

---

## 🛠️ Tech Stack
- **Quantum Framework:** Qiskit (`<1.0`), Qiskit Aer, Qiskit Algorithms, Qiskit Machine Learning
- **Classical ML & Preprocessing:** scikit-learn, NumPy, pandas
- **Visualization:** Matplotlib
