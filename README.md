# 🚲 Bike Demand Prediction & Rebalancing Dashboard

A state-of-the-art interactive **Streamlit** dashboard designed to forecast bike-sharing demand and optimize docking station rebalancing using Machine Learning and Linear Programming.

---

## 📌 Project Overview

Urban bike-sharing systems frequently face the problem of **asymmetrical demand**: bikes accumulate in downhills or residential areas during mornings and get depleted in business districts, or vice versa in the evening. This application addresses this challenge in two phases:
1. **Demand Forecasting:** Predicts docking station bike demand for any future date, hour, and set of weather conditions using pre-trained, cluster-specific machine learning models.
2. **Rebalancing Optimization:** Formulates a **Linear Programming (LP)** model using `PuLP` to find the most cost-effective redistribution plan for transporting bikes between stations to meet forecasted demand while minimizing transport costs, shortages, and capacity overflows.

---

## 🛠️ Architecture & Data Flow

```mermaid
graph TD
    A[Sidebar Inputs: Date, Hour, Weather] --> B[Feature Engineering]
    B -->|Sine/Cosine cyclic encoding| C[Temporal & Weather Features]
    C --> D[Cluster-Specific ML Models]
    D -->|Inference per station cluster| E[Predicted Demand per Station]
    
    E --> F[Linear Programming Rebalancing Engine]
    G[Current Station Bike Levels] --> F
    H[Station Capacities] --> F
    I[Distance Matrix] --> F
    
    F -->|Solves via PuLP solver| J[Optimized Rebalancing Plan]
    J --> K[Interactive Folium Map Overlay]
    E --> K
```

---

## ✨ Features

* **🌦️ Climate & Temporal Simulation:** Adjust temperature, humidity, wind speed, solar radiation, UV index, month, day of week, and hour of the day in real-time to see how demand patterns shift.
* **🤖 Multi-Cluster Machine Learning:** Distributes inference across multiple pre-trained machine learning models (`model_cluster_*.pkl`), customized for different station groups to capture localized usage patterns.
* **🔄 LP-Powered Rebalancing Solver:** Uses a sophisticated mathematical optimization model to output concrete instructions (e.g., *Move 15 bikes from Station A to Station B*) with complete transparency into transport cost and constraint penalties.
* **🗺️ Geospatial Visualizations:** Powered by `folium` and `branca.colormap` to display:
  * Stations sized and color-coded by predicted demand.
  * Vector arrows overlaying the map to show the exact paths of the recommended bike movements.
  * Direct cost and metric breakdowns.

---

## 📁 Repository Structure

```directory
ML Proj/
├── app.py                   # Main Streamlit dashboard application
├── README.md                # Project documentation (this file)
├── data/
│   ├── model_cluster_0.pkl  # Pre-trained ML model for Station Cluster 0
│   ├── model_cluster_1.pkl  # Pre-trained ML model for Station Cluster 1
│   ├── model_cluster_2.pkl  # Pre-trained ML model for Station Cluster 2
│   ├── model_cluster_3.pkl  # Pre-trained ML model for Station Cluster 3
│   ├── model_cluster_4.pkl  # Pre-trained ML model for Station Cluster 4
│   ├── station_locations.csv# Latitude/Longitude details for all stations
│   ├── station_clusters.csv # Cluster assignments for stations
│   ├── station_capacity.csv # Docking capacity constraints per station
│   └── distance_matrix.npy  # Pre-calculated geodesic distance matrix between stations
└── utils/                   # Supporting scripts and utilities
```

---

## 📐 The Optimization Model (Linear Programming)

The rebalancing engine solves the following optimization problem:

### Decision Variables
* $X_{i, j}$ : Integer number of bikes to move from station $i$ to station $j$.
* $\text{Shortage}_j$ : Continuous variable representing unmet demand at station $j$.
* $\text{Excess}_j$ : Continuous variable representing overflow beyond the capacity of station $j$.

### Objective
Minimize the total operational cost:
$$\text{Minimize} \quad \sum_{i \neq j} \left( X_{i, j} \times \text{Distance}_{i, j} \times \text{CostPerKm} \right) + \sum_{j} \left( \text{Shortage}_j \times \text{Penalty}_{short} \right) + \sum_{j} \left( \text{Excess}_j \times \text{Penalty}_{excess} \right)$$

### Constraints
1. **Supply Limit:** You cannot move more bikes out of a station than it currently holds.
   $$\sum_{j \neq i} X_{i, j} \le \text{CurrentBikes}_i \quad \forall i$$
2. **Demand Fulfillment (Soft):** The final inventory after moves should ideally meet predicted demand.
   $$\text{CurrentBikes}_j + \sum_{i \neq j} X_{i, j} - \sum_{k \neq j} X_{j, k} + \text{Shortage}_j \ge \text{PredictedDemand}_j \quad \forall j$$
3. **Capacity Limit (Soft):** The final inventory after moves should not exceed the physical station capacity.
   $$\text{CurrentBikes}_j + \sum_{i \neq j} X_{i, j} - \sum_{k \neq j} X_{j, k} \le \text{Capacity}_j + \text{Excess}_j \quad \forall j$$

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed on your machine.

### 2. Setup Virtual Environment
Run the following commands in your terminal to set up the environment:

```bash
# Navigate to the project directory
cd "c:\Users\farha\Desktop\ML Proj"

# Activate the existing virtual environment (Windows Powershell)
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
Install the required packages:
```bash
pip install streamlit pandas numpy folium streamlit-folium joblib pulp branca
```

### 4. Run the Application
Start the Streamlit dashboard:
```bash
streamlit run app.py
```
Open the provided local URL (usually `http://localhost:8501`) in your browser to experience the dashboard!

---

## 👥 Credits
Developed as part of a Machine Learning & Logistics Optimization project.
