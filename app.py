import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Smart Travel Planner",
    page_icon="🌍",
    layout="wide"
)

# ===============================
# LOAD MODELS
# ===============================
model_clf = pickle.load(open('transport_model.pkl', 'rb'))
model_reg = pickle.load(open('cost_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
kmeans = pickle.load(open('kmeans.pkl', 'rb'))

# ===============================
# CONSTANTS
# ===============================
destinations = ['Goa', 'Manali', 'Jaipur', 'Kerala', 'Ladakh', 'Kashmir']

cluster_names = {
    0: "Over-Budget Struggler",
    1: "Balanced Planner",
    2: "Risky Traveler",
    3: "Luxury Short Tripper"
}

transport_map = {0: "🚌 Bus", 1: "✈️ Flight", 2: "🚆 Train"}

# ===============================
# CUSTOM CSS (🔥 UI MAGIC)
# ===============================
st.markdown("""
<style>
.main {
    background-color: #0E1117;
    color: white;
}

.card {
    padding: 20px;
    border-radius: 15px;
    background: linear-gradient(135deg, #1f2937, #111827);
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    text-align: center;
}

.big-text {
    font-size: 28px;
    font-weight: bold;
}

.small-text {
    color: #9CA3AF;
}

</style>
""", unsafe_allow_html=True)

# ===============================
# HEADER
# ===============================
st.title("🌍 Smart Travel Planner")
st.caption("AI-powered travel insights for smarter decisions ✨")

st.divider()

# ===============================
# INPUT SECTION (2 COLUMNS)
# ===============================
col1, col2 = st.columns(2)

with col1:
    budget = st.slider("💰 Budget", 5000, 100000, 20000)
    trip_days = st.slider("📅 Trip Duration (days)", 1, 10, 4)

with col2:
    distance_km = st.slider("📍 Distance (km)", 100, 2500, 900)
    destination = st.selectbox("🏝 Destination", destinations)

st.divider()

# ===============================
# PREP FUNCTION
# ===============================
def prepare_input(budget, trip_days, distance_km, destination):
    cols = list(model_reg.feature_names_in_)
    user = pd.DataFrame(columns=cols)
    user.loc[0] = 0

    user['budget'] = budget
    user['trip_days'] = trip_days
    user['distance_km'] = distance_km
    user['budget_category'] = 1

    dest_col = f'destination_{destination}'
    if dest_col in user.columns:
        user[dest_col] = 1

    return user

# ===============================
# PREDICT BUTTON
# ===============================
if st.button("🚀 Plan My Trip", use_container_width=True):

    user_input = prepare_input(budget, trip_days, distance_km, destination)

    # -------- COST --------
    reg_features = model_reg.feature_names_in_

    for col in reg_features:
        if col not in user_input.columns:
            user_input[col] = 0

    cost_pred = model_reg.predict(user_input[reg_features])[0]

    user_input['total_cost'] = cost_pred
    user_input['cost_per_day'] = cost_pred / trip_days
    user_input['budget_utilization'] = cost_pred / budget
    user_input['is_over_budget'] = 1 if cost_pred > budget else 0

    # -------- CLUSTER --------
    cluster_features = [
        'budget',
        'trip_days',
        'distance_km',
        'budget_utilization',
        'cost_per_day',
        'is_over_budget',
    ]

    user_scaled = scaler.transform(user_input[cluster_features])
    cluster = kmeans.predict(user_scaled)[0]

    # -------- TRANSPORT --------
    clf_features = model_clf.feature_names_in_

    for col in clf_features:
        if col not in user_input.columns:
            user_input[col] = 0

    transport_idx = model_clf.predict(user_input[clf_features])[0]
    transport = transport_map.get(transport_idx, "Unknown")

    # ===============================
    # RESULTS UI (🔥 CARDS)
    # ===============================
    st.subheader("✨ Your Travel Insights")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="small-text">Traveler Type</div>
            <div class="big-text">{cluster_names.get(cluster)}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="small-text">Transport</div>
            <div class="big-text">{transport}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="small-text">Estimated Cost</div>
            <div class="big-text">₹{int(cost_pred)}</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ===============================
    # INSIGHTS SECTION
    # ===============================
    st.subheader("📊 Insights")

    if cost_pred > budget:
        st.error("⚠️ This trip exceeds your budget!")
    else:
        st.success("✅ This trip is within your budget")

    st.info(f"💸 Cost per day: ₹{int(cost_pred/trip_days)}")

    # Progress bar for budget usage
    utilization = min(int((cost_pred / budget) * 100), 100)
    st.progress(utilization, text=f"Budget Usage: {utilization}%")

    # ===============================
    # SIMPLE VISUAL
    # ===============================
    st.subheader("📈 Budget vs Cost")

    chart_data = pd.DataFrame({
        "Type": ["Budget", "Estimated Cost"],
        "Amount": [budget, cost_pred]
    })

    st.bar_chart(chart_data.set_index("Type"))
