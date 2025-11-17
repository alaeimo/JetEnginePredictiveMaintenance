# **Predictive Maintenance for Jet Engines using CNN-Transformer (CMAPSS RUL Prediction)**

This project implements an **intelligent Remaining Useful Life (RUL) prediction system** for aircraft engines using the NASA **CMAPSS** dataset.
It combines **1D Convolutional Neural Networks (CNN)** and **Transformer encoders** to model degradation behavior in multi-sensor time-series signals.

---

## 🚀 Key Features

```
✔ Hybrid CNN + Transformer model
✔ NASA CMAPSS real engine data
✔ Learns time-dependent degradation
✔ Asymmetric loss (penalizes risky overestimation)
✔ Grid search over hyperparameters
✔ Full evaluation pipeline + visual reports
✔ Supports local & Google Colab execution
```

---

## 🎯 Project Goal

To **predict the Remaining Useful Life of jet engines**, enabling:

* Predictive maintenance
* Reduced failure risk
* Lower maintenance costs
* Safer operation

---

## 📊 Dataset — NASA CMAPSS (FD001)

Includes real flight-cycle degradation data:

* Multiple engines (different lifespans)
* 3 operating conditions
* 21 sensors (temperature, pressure, fan speed, fuel, etc.)
* Failure occurs at cycle end

---

### 📈 Raw Sensor Signals Example

A full sensor signature over time from Engine #3:

![Engine Sensor Signals](./results/engine3_sensor_signals.png)

---

## 🛠 Preprocessing Pipeline

* Compute RUL from max cycle
* Clip RUL at 125 cycles
* Normalize all sensors
* Remove constant (zero-variance) sensors
* Sliding window inputs:

```
Window size = 30 cycles
X shape = (batch, 30, features)
y = RUL at end of window
```

---

## 🧠 Model Architecture

**1. CNN Layers**

* Extract local temporal patterns
* Learn sensor interaction over time

**2. Transformer Encoder**

* Multi-Head Attention
* Learns long-range degradation dynamics
* Residual connections + normalization

**3. Fully Connected Layers**

* Global average pooling
* Dense → Regression output (RUL)

---

## ⚠ Asymmetric Loss Function

Overestimating RUL is **dangerous**, so it is penalized more:

```python
loss = MSE + λ * max(0, y_pred - y_true)
```

λ ∈ {5, 10, 20}

---

## 🔍 Hyperparameter Search

Grid search over:

* Learning rate → 1e-3, 5e-4
* λ (overestimation penalty) → 5, 10, 20
* CNN filters → 32, 64

Best model saved as:

```
best_lr{lr}_lam{λ}_ch{cnn}.keras
```

---

## 📈 Model Evaluation

### True vs Predicted RUL (Line Graph)

Shows cycle-by-cycle prediction trend:

![Line Graph](./results/linegraph_pred_vs_true_rul.png)

---

### True vs Predicted RUL (Scatter Plot)

Ideal model → diagonal alignment:

![Scatter](./results/pred_vs_true_rul.png)

---

### Error Distribution

Insight into whether model:

* underestimates (safe)
* overestimates (risky)

![Error Distribution](./results/rul_error_distribution.png)

---

## 🧪 How to Run

### Run in Google Colab

* Open notebook
* Set:

```python
run_in_colab = True
```

* Execute all cells

### Or run locally:

```bash
pip install -r requirements.txt
```

---

## 🏁 Outputs Automatically Saved

Inside **/results/**:

* `grid_search_summary.csv`
* `final_predictions.csv`
* RUL plots (see above)
* Error histograms
* Saved models

---

## 🏭 Real-World Applications

* Jet engine maintenance
* Turbine & rotor diagnostics
* Industrial IoT
* Remaining life forecasting
* Fault prognosis systems

---

## 📜 License

Released under the **MIT License**
Free to use, fork, and modify.

---

## 👤 Author

**Mohammad Alaei**
AI Researcher & Computer Engineer
🔗 [https://alaeimo.ir](https://alaeimo.ir)

