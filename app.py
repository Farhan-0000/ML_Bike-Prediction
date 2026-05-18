import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from streamlit_folium import folium_static
import joblib
from datetime import datetime
from pulp import LpMinimize, LpProblem, LpVariable, lpSum, LpStatus, value


# ---------------------------
# PAGE SETUP
# ---------------------------
st.set_page_config(page_title="Bike Demand Dashboard", layout="wide")
st.title("🚲 Bike Demand Prediction Dashboard")

# ---------------------------
# LOAD DATA
# ---------------------------
@st.cache_data
def load_data():
    stations = pd.read_csv("data/station_locations.csv")
    clusters = pd.read_csv("data/station_clusters.csv")
    capacities = pd.read_csv("data/station_capacity.csv")
    df = stations.merge(clusters, on="station_id", how="left")
    df = df.merge(capacities, on="station_id", how="left")
    df["estimated_capacity"] = df["estimated_capacity"].fillna(20)
    return df

station_info = load_data()
st.success(f"Loaded {len(station_info)} stations successfully!")

# ---------------------------
# LOAD MODELS
# ---------------------------
@st.cache_resource
def load_models():
    import glob
    model_files = glob.glob("data/model_cluster_*.pkl")
    models = {}
    for f in model_files:
        cid = int(f.split("_")[-1].split(".")[0])
        models[cid] = joblib.load(f)
    return models

models = load_models()
st.info(f"Loaded {len(models)} trained models.")

# ---------------------------
# PREDICTION FUNCTION
# ---------------------------
@st.cache_data(show_spinner=False)
def predict_demand_for_hour(target_datetime, _models, station_info, weather_inputs):


    """Predict demand for each station at a specific time"""
    hour = target_datetime.hour
    dow = target_datetime.weekday()
    month = target_datetime.month
    is_weekday = 1 if dow < 5 else 0

    # Combine time and weather features
    base = {
        "hour": hour,
        "day_of_week": dow,
        "month": month,
        "is_weekday": is_weekday,
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
    }

    # Add weather features from sidebar
    base.update(weather_inputs)

    X = pd.DataFrame([base])
    preds = []
    for _, s in station_info.iterrows():
        cid = int(s["cluster_label"])
        model = _models.get(cid)
        if model is None:
            p = 0
        else:
            p = model.predict(X)[0]
        preds.append(max(0, p))

    station_info["predicted_demand"] = preds
    return station_info

def get_rebalancing_plan(
    predictions, 
    current_bike_levels, 
    station_capacities, 
    distance_matrix,
    cost_per_km=0.5,
    penalty_per_shortage=10.0,
    penalty_per_excess=2.0,
    max_bikes_per_truck=50,
    max_moves_per_station=None
):
    """
    Optimize bike rebalancing using linear programming
    
    Parameters:
    -----------
    predictions : array-like
        Predicted demand for each station
    current_bike_levels : array-like
        Current number of bikes at each station
    station_capacities : array-like
        Maximum capacity of each station
    distance_matrix : numpy array
        Distance matrix between stations (km)
    cost_per_km : float
        Cost per kilometer for truck transport
    penalty_per_shortage : float
        Penalty for each bike shortage
    penalty_per_excess : float
        Penalty for each bike over capacity
    max_bikes_per_truck : int
        Maximum bikes that can be transported
    max_moves_per_station : int or None
        Maximum number of bikes to move from any station
        
    Returns:
    --------
    dict with keys:
        - 'moves': list of dicts with 'from', 'to', 'bikes'
        - 'status': solver status
        - 'total_cost': total cost of rebalancing
        - 'transport_cost': cost of transportation
        - 'shortage_cost': cost of shortages
        - 'excess_cost': cost of excess bikes
        - 'final_levels': final bike levels after rebalancing
        - 'shortages': shortage at each station
        - 'excesses': excess at each station
    """
    n_stations = len(predictions)
    
    # Create the optimization problem
    prob = LpProblem("Bike_Rebalancing", LpMinimize)
    
    # Decision variables
    # X[i][j] = number of bikes to move from station i to station j
    X = {}
    for i in range(n_stations):
        for j in range(n_stations):
            if i != j:
                X[i, j] = LpVariable(f"move_{i}_to_{j}", lowBound=0, cat='Integer')
    
    # Shortage and excess variables (soft constraints)
    shortage = {}
    excess = {}
    for j in range(n_stations):
        shortage[j] = LpVariable(f"shortage_{j}", lowBound=0, cat='Continuous')
        excess[j] = LpVariable(f"excess_{j}", lowBound=0, cat='Continuous')
    
    # Objective function: minimize total cost
    # Cost = transport cost + shortage penalty + excess penalty
    transport_cost = lpSum(
        X[i, j] * distance_matrix[i, j] * cost_per_km
        for i in range(n_stations)
        for j in range(n_stations)
        if i != j
    )
    
    shortage_cost = lpSum(
        shortage[j] * penalty_per_shortage
        for j in range(n_stations)
    )
    
    excess_cost = lpSum(
        excess[j] * penalty_per_excess
        for j in range(n_stations)
    )
    
    prob += transport_cost + shortage_cost + excess_cost
    
    # Constraints
    
    # 1. Supply constraint: Can't move more bikes than available at station
    for i in range(n_stations):
        outgoing_bikes = lpSum(X[i, j] for j in range(n_stations) if i != j)
        prob += outgoing_bikes <= current_bike_levels[i], f"supply_constraint_{i}"
    
    # 2. Demand constraint: Final bikes should meet predicted demand
    for j in range(n_stations):
        incoming_bikes = lpSum(X[i, j] for i in range(n_stations) if i != j)
        outgoing_bikes = lpSum(X[j, i] for i in range(n_stations) if i != j)
        final_bikes = current_bike_levels[j] + incoming_bikes - outgoing_bikes
        
        # Allow shortage (soft constraint)
        prob += final_bikes + shortage[j] >= predictions[j], f"demand_constraint_{j}"
    
    # 3. Capacity constraint: Can't exceed station capacity
    for j in range(n_stations):
        incoming_bikes = lpSum(X[i, j] for i in range(n_stations) if i != j)
        outgoing_bikes = lpSum(X[j, i] for i in range(n_stations) if i != j)
        final_bikes = current_bike_levels[j] + incoming_bikes - outgoing_bikes
        
        # Allow excess (soft constraint)
        prob += final_bikes <= station_capacities[j] + excess[j], f"capacity_constraint_{j}"
    
    # 4. Optional: Limit moves per station (for practical truck routing)
    if max_moves_per_station is not None:
        for i in range(n_stations):
            outgoing_bikes = lpSum(X[i, j] for j in range(n_stations) if i != j)
            prob += outgoing_bikes <= max_moves_per_station, f"max_moves_from_{i}"
    
    # 5. Optional: Truck capacity constraint (simplified - assumes single truck)
    # For multiple trucks, this would need to be more complex
    total_bikes_moved = lpSum(
        X[i, j] for i in range(n_stations) for j in range(n_stations) if i != j
    )
    # prob += total_bikes_moved <= max_bikes_per_truck * 10  # Allow multiple trips
    
    # Solve the problem
    prob.solve()
    
    # Extract results
    status = LpStatus[prob.status]
    
    moves = []
    for i in range(n_stations):
        for j in range(n_stations):
            if i != j:
                bikes = X[i, j].varValue
                if bikes is not None and bikes > 0.5:  # Round to nearest integer
                    moves.append({
                        'from_station': i,
                        'to_station': j,
                        'bikes': int(round(bikes)),
                        'distance_km': distance_matrix[i, j],
                        'cost': distance_matrix[i, j] * cost_per_km * bikes
                    })
    
    # Calculate final levels
    final_levels = current_bike_levels.copy()
    for move in moves:
        final_levels[move['from_station']] -= move['bikes']
        final_levels[move['to_station']] += move['bikes']
    
    # Calculate shortages and excesses
    shortages = np.array([shortage[j].varValue or 0 for j in range(n_stations)])
    excesses = np.array([excess[j].varValue or 0 for j in range(n_stations)])
    
    result = {
        'moves': moves,
        'status': status,
        'total_cost': value(prob.objective),
        'transport_cost': sum(move['cost'] for move in moves),
        'shortage_cost': sum(shortages) * penalty_per_shortage,
        'excess_cost': sum(excesses) * penalty_per_excess,
        'final_levels': final_levels,
        'shortages': shortages,
        'excesses': excesses,
        'total_bikes_moved': sum(move['bikes'] for move in moves)
    }
    
    return result

# ---------------------------
# SIDEBAR CONTROLS
# ---------------------------
st.sidebar.header("Simulation Settings")

date = st.sidebar.date_input("Select date", datetime(2024, 8, 15))
hour = st.sidebar.slider("Select hour of day", 0, 23, 8)
target_time = datetime.combine(date, datetime.min.time()) + pd.to_timedelta(hour, "h")

st.sidebar.write(f"⏰ Selected time: {target_time.strftime('%Y-%m-%d %H:%M')}")

st.sidebar.markdown("---")
st.sidebar.subheader("🌦️ Weather Conditions")

# Add sliders for key weather features
temp = st.sidebar.slider("Temperature (°C)", 0.0, 40.0, 20.0)
feelslike = st.sidebar.slider("Feels Like (°C)", 0.0, 40.0, 20.0)
humidity = st.sidebar.slider("Humidity (%)", 0, 100, 60)
windspeed = st.sidebar.slider("Wind Speed (km/h)", 0, 50, 10)
precip = st.sidebar.slider("Precipitation (mm)", 0.0, 20.0, 0.0)
cloudcover = st.sidebar.slider("Cloud Cover (%)", 0, 100, 50)
solarradiation = st.sidebar.slider("Solar Radiation (W/m²)", 0, 1000, 200)
solarenergy = st.sidebar.slider("Solar Energy (MJ/m²)", 0.0, 10.0, 5.0)
uvindex = st.sidebar.slider("UV Index", 0, 12, 5)

st.sidebar.markdown("---")
run_opt = st.sidebar.checkbox("🔁 Show Rebalancing Plan", value=False)


# ---------------------------
# PREDICT & DISPLAY MAP
# ---------------------------
st.subheader("🗺️ Predicted Demand Map")

# Combine the user-selected weather inputs into a single dictionary
weather_inputs = {
    "temp": temp,
    "feelslike": feelslike,
    "humidity": humidity,
    "windspeed": windspeed,
    "precip": precip,
    "cloudcover": cloudcover,
    "solarradiation": solarradiation,
    "solarenergy": solarenergy,
    "uvindex": uvindex
}

# Call your function with time, models, station data, and weather
df_pred = predict_demand_for_hour(target_time, models, station_info.copy(), weather_inputs)

# ---------------------------
# COLOR SCALE FOR DEMAND
# ---------------------------
import branca.colormap as cm

# ---------------------------
# MAP RENDERING (SAFE VERSION)
# ---------------------------

# Define color scale
min_demand = df_pred["predicted_demand"].min()
max_demand = df_pred["predicted_demand"].max()
colormap = cm.LinearColormap(
    colors=["green", "yellow", "red"],
    vmin=min_demand,
    vmax=max_demand,
    caption="Predicted Demand (bikes/hour)"
)

# Cache predictions for quick re-renders
st.session_state["predictions"] = df_pred.copy()

# Function to build map safely
def build_map(df, result=None):
    m = folium.Map(
        location=[df["latitude"].mean(), df["longitude"].mean()],
        zoom_start=13,
        tiles="CartoDB positron"
    )

    # Add station markers
    for _, row in df.iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=4 + row["predicted_demand"] / 3,
            popup=f"<b>{row['station_name']}</b><br>Predicted Demand: {row['predicted_demand']:.1f}",
            color=colormap(row["predicted_demand"]),
            fill=True,
            fill_color=colormap(row["predicted_demand"]),
            fill_opacity=0.8
        ).add_to(m)

    # Add rebalancing arrows if optimization results exist
    if result is not None and len(result.get("moves", [])) > 0:
        for move in sorted(result["moves"], key=lambda x: x["bikes"], reverse=True)[:20]:
            i, j = move["from_station"], move["to_station"]
            from_row = df.iloc[i]
            to_row = df.iloc[j]
            folium.PolyLine(
                [(from_row["latitude"], from_row["longitude"]),
                 (to_row["latitude"], to_row["longitude"])],
                color="blue",
                weight=1 + move["bikes"] / 10,
                opacity=0.7
            ).add_to(m)

    colormap.add_to(m)
    return m

# Show optimization if enabled
if run_opt:
    st.subheader("♻️ Optimization / Rebalancing Results")

    np.random.seed(42)
    current_bikes = np.random.randint(5, 25, size=len(df_pred))
    capacities = df_pred["estimated_capacity"].values
    predicted_demand = df_pred["predicted_demand"].values

    distance_matrix = np.load("data/distance_matrix.npy")

    with st.spinner("Running optimization..."):
        result = get_rebalancing_plan(
            predictions=predicted_demand,
            current_bike_levels=current_bikes,
            station_capacities=capacities,
            distance_matrix=distance_matrix,
            cost_per_km=0.5,
            penalty_per_shortage=10.0,
            penalty_per_excess=2.0,
        )

    st.success(
        f"Optimization complete! {len(result['moves'])} moves, "
        f"{result['total_bikes_moved']} bikes rebalanced, "
        f"Total cost: ${result['total_cost']:.2f}"
    )

    # Build and display map with overlay
    m = build_map(df_pred, result)
    folium_static(m, width=1200, height=700)


    # Summary metrics
    st.markdown("### 📊 Optimization Summary")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Moves", len(result["moves"]))
    with col2:
        st.metric("Total Bikes Moved", result["total_bikes_moved"])
    with col3:
        st.metric("Total Cost ($)", f"{result['total_cost']:.2f}")

    st.markdown("#### Cost Breakdown")
    st.write(f"- 🚚 Transport Cost: ${result['transport_cost']:.2f}")
    st.write(f"- 📉 Shortage Penalty: ${result['shortage_cost']:.2f}")
    st.write(f"- 💰 Excess Penalty: ${result['excess_cost']:.2f}")

else:
    # Only render once if optimization is off
    m = build_map(df_pred)
    folium_static(m, width=1200, height=700)




