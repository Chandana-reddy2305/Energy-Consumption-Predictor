


import pandas as pd
import streamlit as st
import joblib
import datetime
import altair as alt

# Load model
model = joblib.load("Random_forest_model (2).pkl")

# Expected model columns
model_columns = [
    'num_occupants', 'house_size_sqft', 'monthly_income', 'outside_temp_celsius',
    'year', 'month', 'day', 'season', 'heating_type_Electric', 'heating_type_Gas',
    'heating_type_None', 'cooling_type_AC', 'cooling_type_Fan', 'cooling_type_None',
    'manual_override_Y', 'manual_override_N', 'is_weekend', 'temp_above_avg',
    'income_per_person', 'square_feet_per_person', 'high_income_flag', 'low_temp_flag',
    'season_spring', 'season_summer', 'season_fall', 'season_winter',
    'day_of_week_0', 'day_of_week_6', 'energy_star_home'
]

# Set page config
st.set_page_config(layout="wide", page_title="Energy Predictor", page_icon="⚡")

# Custom styling for a dark, vibrant gradient background with white text
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(to right, #001219, #005f73); /* A more modern dark blue/teal gradient */
        color: white;
    }
    .stSidebar {
        background-color: rgba(0, 0, 0, 0.3);
        color: white;
    }
    h1, h2, h3, h4, h5, h6, p, li, div, .st-eb, .st-da, .st-dh, label, .stMetricLabel, .stMetricValue {
        color: white;
    }
    .metric {
        font-size: 24px;
        color: #ff6347;
    }
    .stMetricValue {
        color: #ff6347 !important; /* Ensure this color is applied */
        font-weight: bold;
    }
    .stButton>button {
        background-color: #ff6347;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ---
# Main App Structure
# ---

# Title
st.title("🔋 ENERGY CONSUMPTION PREDICTION 🔋")
st.markdown("### Predict your home's daily energy usage based on key factors.")

# Upload file functionality
uploaded_file = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])
if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.subheader("📄 Uploaded Data Preview")
        st.dataframe(df.head())
    except Exception as e:
        st.error(f"Error reading file: {e}")
        st.info("Please ensure your CSV file is correctly formatted.")

# ---
# Sidebar Inputs
# ---
st.sidebar.header("🏡 Input Parameters")

# Create two columns for a cleaner sidebar layout
col1, col2 = st.sidebar.columns(2)

with col1:
    num_occupants = st.number_input("Number of Occupants", min_value=1, value=4, step=1)
    monthly_income = st.number_input("Monthly Income (₹)", min_value=1000, value=50000, step=1000)
    heating_type = st.selectbox("Heating Type", ["Electric", "Gas", "None"])
    manual_override = st.radio("Manual Override", ["Y", "N"])
    
with col2:
    house_size_sqft = st.number_input("House Size (sqft)", min_value=500, value=2500, step=100)
    outside_temp_celsius = st.number_input("Outside Temp (°C)", min_value=-10, max_value=45, value=25)
    cooling_type = st.selectbox("Cooling Type", ["AC", "Fan", "None"])
    energy_star_home = st.checkbox("Energy Star Certified Home", value=False)
    
# 📅 Date picker
selected_date = st.sidebar.date_input("Select Date", datetime.date.today())
year = selected_date.year
month = selected_date.month
day = selected_date.day
day_of_week = selected_date.weekday()

# ---
# Derived Features
# ---

# Season logic
if month in [12, 1, 2]:
    season_label = "winter"
elif month in [3, 4, 5]:
    season_label = "spring"
elif month in [6, 7, 8]:
    season_label = "summer"
else:
    season_label = "fall"

is_weekend = int(day_of_week >= 5)
temp_above_avg = int(outside_temp_celsius > 28) # A new threshold for "above average"
income_per_person = monthly_income / num_occupants
square_feet_per_person = house_size_sqft / num_occupants
high_income_flag = int(monthly_income > 40000)
low_temp_flag = int(outside_temp_celsius < 10) # Adjusted low temp threshold

# Input dictionary for the model
input_data = {
    'num_occupants': num_occupants,
    'house_size_sqft': house_size_sqft,
    'monthly_income': monthly_income,
    'outside_temp_celsius': outside_temp_celsius,
    'year': year,
    'month': month,
    'day': day,
    'season': {'winter': 1, 'spring': 2, 'summer': 3, 'fall': 4}[season_label], # Integer mapping for seasons
    'heating_type_Electric': int(heating_type == "Electric"),
    'heating_type_Gas': int(heating_type == "Gas"),
    'heating_type_None': int(heating_type == "None"),
    'cooling_type_AC': int(cooling_type == "AC"),
    'cooling_type_Fan': int(cooling_type == "Fan"),
    'cooling_type_None': int(cooling_type == "None"),
    'manual_override_Y': int(manual_override == "Y"),
    'manual_override_N': int(manual_override == "N"),
    'is_weekend': is_weekend,
    'temp_above_avg': temp_above_avg,
    'income_per_person': income_per_person,
    'square_feet_per_person': square_feet_per_person,
    'high_income_flag': high_income_flag,
    'low_temp_flag': low_temp_flag,
    'season_spring': int(season_label == 'spring'),
    'season_summer': int(season_label == 'summer'),
    'season_fall': int(season_label == 'fall'),
    'season_winter': int(season_label == 'winter'),
    'day_of_week_0': int(day_of_week == 0),
    'day_of_week_6': int(day_of_week == 6),
    'energy_star_home': int(energy_star_home)
}

# Create DataFrame and align columns for model
input_df = pd.DataFrame([input_data])
missing_cols = set(model_columns) - set(input_df.columns)
for col in missing_cols:
    input_df[col] = 0
input_df = input_df[model_columns]

# ---
# Prediction and Visualization
# ---

if st.button("Predict Energy Consumption", key="predict_button"):
    try:
        prediction = model.predict(input_df)[0]
        st.markdown("<br>", unsafe_allow_html=True)
        st.metric(label="Predicted Energy Consumption (kWh)", value=f"{prediction:.2f}")

        # Summary of Inputs
        st.markdown("---")
        st.subheader("📋 Summary of Inputs")
        col_summary_1, col_summary_2 = st.columns(2)
        with col_summary_1:
            st.markdown("#### 🏠 Household Details")
            st.info(f"**Occupants:** {num_occupants}")
            st.info(f"**House Size:** {house_size_sqft} sqft")
            st.info(f"**Monthly Income:** ₹{monthly_income}")
            st.info(f"**Income per Person:** ₹{income_per_person:.2f}")

        with col_summary_2:
            st.markdown("#### ⚙️ Environmental & System Info")
            st.info(f"**Outside Temp:** {outside_temp_celsius}°C")
            st.info(f"**Season:** {season_label.capitalize()}")
            st.info(f"**Heating:** {heating_type}")
            st.info(f"**Cooling:** {cooling_type}")
            st.info(f"**Energy Star Home:** {'Yes' if energy_star_home else 'No'}")
        
        # Derived Feature Flags Visualization
        st.markdown("---")
        st.subheader("📊 Derived Feature Flags")
        flags = {
            "High Income": high_income_flag,
            "Low Temp": low_temp_flag,
            "Weekend": is_weekend,
            "Temp Above Avg": temp_above_avg,
            "Energy Star Home": int(energy_star_home)
        }
        
        chart_data = pd.DataFrame({
            'Feature': list(flags.keys()),
            'Status': ['Enabled' if val == 1 else 'Disabled' for val in flags.values()],
            'Value': list(flags.values())
        })
        
        chart = alt.Chart(chart_data).mark_bar().encode(
            x=alt.X('Feature:N', axis=None, title=None), # Hide x-axis label
            y=alt.Y('Value:Q', title='Flag Status'),
            color=alt.Color('Status:N', scale=alt.Scale(domain=['Enabled', 'Disabled'], range=['#ff6347', '#CCCCCC']), title="Status"),
            tooltip=['Feature', 'Status']
        ).properties(
            title="Overview of Key Features"
        ).interactive()
        
        st.altair_chart(chart, use_container_width=True)

        st.snow()
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
