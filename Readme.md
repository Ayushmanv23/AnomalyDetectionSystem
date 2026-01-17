# Industrial Reliability Anomaly Detection System

A production-oriented anomaly detection system for industrial sensor data that identifies abnormal machine behavior early, explains root causes, and supports preventive maintenance decisions.

This project is designed using **industry reliability engineering principles** and **big-tech operational thinking**, not academic classification-based ML.

---

## 📌 Problem Statement

Asset-heavy industries such as mining, power plants, oil & gas, and manufacturing rely on continuous sensor data to monitor equipment health.  
However:

- Equipment failures are **rare and poorly labeled**
- Static thresholds generate excessive false alarms
- Failures usually occur **after prolonged abnormal behavior**

The challenge is to **detect abnormal behavior early**, without relying on failure labels, and provide **actionable insights** for engineers.

---

## 🎯 Solution Overview

This system builds a **behavioral baseline** of normal machine operation using historical sensor data and flags deviations using an **ensemble anomaly detection approach**.

Key characteristics:
- Unsupervised learning (no failure labels required)
- Multi-model consensus scoring
- Root cause attribution (sensor-level)
- Adaptive thresholds
- Drift-aware design

The system focuses on **reliability monitoring**, not failure prediction.

---

## 🏗️ System Architecture

                         Sensor Logs
                             ↓
                   Behavioral Feature Store
                             ↓
                  Anomaly Detection Ensemble
                     ├─ Isolation Forest
                     ├─ PCA Reconstruction Error
                             ↓
                   Consensus Scoring Layer
                             ↓
                   Root Cause Attribution
                             ↓ 
                Operational Metrics & Alerts

---

## 🔍 What the System Outputs

For each time window / observation:

- **Anomaly Score** – relative risk level
- **Status** – Normal / Anomaly
- **Root Cause Sensor** – most deviating behavior
- **Trend Information** – for reliability analysis

This output is directly usable by:
- Maintenance engineers
- Reliability teams
- Asset managers

---

## 📊 Real-World Value

✅ Detects abnormal behavior **before failures occur**  
✅ Reduces unplanned downtime  
✅ Prevents alert fatigue through ensemble agreement  
✅ Helps engineers prioritize inspections  
✅ Scales across assets and sites  

> This system does not predict failures — it provides **early, actionable risk signals**.

---

## 📂 Project Structure

industrial_anomaly_system/
│
├── data/
│ └── sensor_logs.csv
│
├── core/
│ ├── feature_store.py # Behavioral feature engineering
│ ├── models.py # Anomaly detection models
│ ├── ensemble.py # Consensus scoring logic
│ ├── attribution.py # Root cause analysis
│ └── drift.py # Concept drift detection
│
├── pipeline/
│ ├── offline_train.py # Baseline learning
│ └── online_inference.py # Anomaly detection
│
├── metrics/
│ └── reliability_metrics.py
│
├── requirements.txt
└── README.md

---

## 📦 Dataset

This project uses real industrial-style sensor data from Kaggle:

**Legacy Industrial Equipment Sensor Logs**  
🔗 https://www.kaggle.com/datasets/colabsss/legacy-industrial-equipment-sensor-logs

Steps:
1. Download the dataset
2. Rename the CSV to `sensor_logs.csv`
3. Place it inside the `data/` directory

---

## ⚙️ Installation & Setup

### 1. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate   # Windows


