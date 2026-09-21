import streamlit as st
import math
import pandas as pd

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="Biogas Energy Simulator",
    page_icon="♻️",
    layout="wide",
)

# ---------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------
CH4_CALORIFIC_VALUE = 9.97       # kWh per m³ CH4
PHONE_CHARGE_KWH = 0.01
COOKING_BIOGAS_PER_HOUR = 0.30
AVG_LPG_CYLINDER_KWH = 180.34

# ---------------------------------------------------------
# WASTE TYPES
# ---------------------------------------------------------
waste_list = [
    {
        "name": "Agricultural Waste",
        "biogas_yield": 0.40,
        "methane_frac": 0.52,
        "decay_rate": 0.08,
        "vs_fraction": 0.80,
    },
    {
        "name": "Household Waste",
        "biogas_yield": 0.55,
        "methane_frac": 0.60,
        "decay_rate": 0.20,
        "vs_fraction": 0.85,
    },
    {
        "name": "Garden Waste",
        "biogas_yield": 0.33,
        "methane_frac": 0.50,
        "decay_rate": 0.06,
        "vs_fraction": 0.75,
    },
    {
        "name": "Paper Waste",
        "biogas_yield": 0.25,
        "methane_frac": 0.52,
        "decay_rate": 0.05,
        "vs_fraction": 0.90,
    },
    {
        "name": "Cow Dung",
        "biogas_yield": 0.25,
        "methane_frac": 0.55,
        "decay_rate": 0.10,
        "vs_fraction": 0.70,
    },
]

waste_names = [w["name"] for w in waste_list]


# ---------------------------------------------------------
# TEMPERATURE CORRECTION
# ---------------------------------------------------------
def temperature_correction(base_yield, temperature):
    alpha = 0.02
    return base_yield * (1 + alpha * (temperature - 35))


# ---------------------------------------------------------
# SIMULATION
# ---------------------------------------------------------
def run_simulation(
    biogas_yield,
    methane_fraction,
    decay_rate,
    vs_input,
    days,
    avg_temperature,
    temperature_variation,
):

    substrate_initial = vs_input
    substrate_previous = substrate_initial

    records = []

    total_biogas = 0.0
    total_methane = 0.0
    total_energy = 0.0

    for day in range(1, days + 1):

        # Alternating daily temperature
        temperature = (
            avg_temperature
            + ((-1) ** day) * temperature_variation
        )

        # Temperature-adjusted biogas yield
        adjusted_yield = temperature_correction(
            biogas_yield,
            temperature
        )

        # Remaining substrate
        substrate_now = (
            substrate_initial
            * math.exp(-decay_rate * day)
        )

        # Substrate consumed during this day
        substrate_decomposed = (
            substrate_previous - substrate_now
        )

        # Biogas produced
        biogas = adjusted_yield * substrate_decomposed

        # Methane produced
        methane = biogas * methane_fraction

        # Energy
        energy = methane * CH4_CALORIFIC_VALUE

        records.append(
            {
                "Day": day,
                "Temperature (°C)": temperature,
                "Biogas (m³)": biogas,
                "Methane (m³)": methane,
                "Energy (kWh)": energy,
            }
        )

        total_biogas += biogas
        total_methane += methane
        total_energy += energy

        substrate_previous = substrate_now

    df = pd.DataFrame(records)

    return (
        df,
        total_biogas,
        total_methane,
        total_energy,
    )


# =========================================================
# TITLE
# =========================================================

st.title("♻️ Waste-to-Energy Biogas Simulator")
st.caption(
    "Anaerobic Digestion • Interactive Python Simulation"
)

st.divider()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("⚙️ Simulation Controls")

mode = st.sidebar.radio(
    "Simulation Mode",
    ["Individual Waste", "Mixed Waste"]
)

days = st.sidebar.slider(
    "Days to Simulate",
    min_value=5,
    max_value=60,
    value=30
)

avg_temperature = st.sidebar.number_input(
    "Average Temperature (°C)",
    min_value=10.0,
    max_value=55.0,
    value=35.0,
    step=0.5
)

temperature_variation = st.sidebar.number_input(
    "Daily Temperature Variation (±°C)",
    min_value=0.0,
    max_value=10.0,
    value=2.0,
    step=0.5
)


# =========================================================
# INDIVIDUAL WASTE
# =========================================================

if mode == "Individual Waste":

    st.header("🗑️ Individual Waste Simulation")

    selected = st.selectbox(
        "Select Waste Type",
        waste_names
    )

    weight = st.number_input(
        "Enter waste weight (kg)",
        min_value=1.0,
        max_value=10000.0,
        value=50.0,
        step=1.0
    )

    waste = waste_list[
        waste_names.index(selected)
    ]

    vs_input = (
        weight * waste["vs_fraction"]
    )

    df, total_biogas, total_methane, total_energy = (
        run_simulation(
            waste["biogas_yield"],
            waste["methane_frac"],
            waste["decay_rate"],
            vs_input,
            days,
            avg_temperature,
            temperature_variation,
        )
    )


# =========================================================
# MIXED WASTE
# =========================================================

else:

    st.header("🍱 Mixed Waste Simulation")

    weight = st.number_input(
        "Total Mixed Waste Weight (kg)",
        min_value=1.0,
        max_value=20000.0,
        value=100.0,
        step=1.0
    )

    st.subheader("Composition (%)")

    col1, col2 = st.columns(2)

    percentages = []

    for i, name in enumerate(waste_names):

        column = col1 if i % 2 == 0 else col2

        with column:

            percentage = st.number_input(
                name,
                min_value=0.0,
                max_value=100.0,
                value=20.0,
                step=1.0
            )

            percentages.append(
                percentage / 100
            )

    total_percentage = sum(percentages)

    st.write(
        f"**Total Composition: "
        f"{total_percentage * 100:.1f}%**"
    )

    if abs(total_percentage - 1.0) > 0.001:

        st.error(
            "⚠️ Waste percentages must add up to exactly 100%."
        )

        st.stop()

    # Weighted properties
    biogas_yield_mix = sum(
        percentages[i]
        * waste_list[i]["biogas_yield"]
        for i in range(len(waste_list))
    )

    methane_fraction_mix = sum(
        percentages[i]
        * waste_list[i]["methane_frac"]
        for i in range(len(waste_list))
    )

    decay_rate_mix = sum(
        percentages[i]
        * waste_list[i]["decay_rate"]
        for i in range(len(waste_list))
    )

    vs_fraction_mix = sum(
        percentages[i]
        * waste_list[i]["vs_fraction"]
        for i in range(len(waste_list))
    )

    vs_input = (
        weight * vs_fraction_mix
    )

    (
        df,
        total_biogas,
        total_methane,
        total_energy,
    ) = run_simulation(
        biogas_yield_mix,
        methane_fraction_mix,
        decay_rate_mix,
        vs_input,
        days,
        avg_temperature,
        temperature_variation,
    )


# =========================================================
# RESULTS
# =========================================================

st.divider()

st.header("📊 Simulation Results Dashboard")


# ---------------------------------------------------------
# MAIN METRICS
# ---------------------------------------------------------

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Biogas",
    f"{total_biogas:.2f} m³"
)

col2.metric(
    "Total Methane",
    f"{total_methane:.2f} m³"
)

col3.metric(
    "Total Energy",
    f"{total_energy:.2f} kWh"
)


# ---------------------------------------------------------
# EQUIVALENT OUTPUTS
# ---------------------------------------------------------

col4, col5, col6 = st.columns(3)

lpg_saved = (
    total_energy / AVG_LPG_CYLINDER_KWH
)

phone_charges = (
    total_energy / PHONE_CHARGE_KWH
)

cooking_hours = (
    total_biogas / COOKING_BIOGAS_PER_HOUR
)

col4.metric(
    "🔥 LPG Cylinders Equivalent",
    f"{lpg_saved:.2f}"
)

col5.metric(
    "📱 Phone Charges",
    f"{phone_charges:.0f}"
)

col6.metric(
    "🍳 Cooking Hours",
    f"{cooking_hours:.2f}"
)


# =========================================================
# CHARTS
# =========================================================

st.divider()

st.subheader("📈 Daily Biogas Production")

st.line_chart(
    df.set_index("Day")[
        "Biogas (m³)"
    ]
)


st.subheader("🔥 Methane & Energy Output")

st.area_chart(
    df.set_index("Day")[
        ["Methane (m³)", "Energy (kWh)"]
    ]
)


# =========================================================
# TABLE
# =========================================================

st.subheader("📄 Simulation Data")

with st.expander("View Full Simulation Data"):

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# FINAL MESSAGE
# =========================================================

st.success(
    "✅ Simulation completed successfully!"
)