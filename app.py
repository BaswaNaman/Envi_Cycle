import math

import pandas as pd
import streamlit as st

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
# Reference implementation. static/sim.js mirrors it; `node check_sim.mjs` verifies they agree.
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
# UI: the whole frontend is the 3D page in static/ (three.js + GSAP).
# Streamlit only serves it full-screen. Run `python build_data.py` after editing
# waste_list/constants above or retraining, so static/data.json stays in sync.
# =========================================================
st.html(
    "<style>header,footer,[data-testid=stSidebar],[data-testid=stToolbar],[data-testid=stDecoration]{display:none!important}"
    ".stApp,.block-container{padding:0!important;margin:0!important;max-width:100%!important;background:#05070a}"
    "iframe{position:fixed;inset:0;width:100vw;height:100vh;border:0}</style>"
)
st.iframe("/app/static/index.html", height=900)
