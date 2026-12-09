# Anaerobic Digestionmodel

An interactive Streamlit simulator for estimating biogas, methane, and energy production from biodegradable waste during anaerobic digestion.

## Overview

The simulator models daily substrate decomposition over a selected period and presents the resulting gas and energy production in an interactive dashboard. It supports both a single waste stream and a weighted mixture of several waste types.

## Features

- Simulate **Individual Waste** or **Mixed Waste**.
- Model agricultural waste, household waste, garden waste, paper waste, and cow dung.
- Configure:
  - Waste weight
  - Simulation duration from 5 to 60 days
  - Average temperature
  - Daily temperature variation
  - Mixed-waste composition
- Apply temperature-adjusted biogas yields.
- Estimate:
  - Total biogas production in m³
  - Total methane production in m³
  - Energy output in kWh
  - LPG-cylinder equivalent
  - Approximate phone charges
  - Cooking hours
- Explore daily production with charts and inspect the complete simulation table.

## Model summary

For each simulated day, the app:

1. Alternates the daily temperature around the configured average.
2. Adjusts the base biogas yield using the temperature correction factor.
3. Calculates remaining substrate using exponential decay.
4. Converts decomposed substrate into biogas using the selected waste yield.
5. Estimates methane from the configured methane fraction.
6. Converts methane to energy using a calorific value of 9.97 kWh/m³.

For mixed waste, yield, methane fraction, decay rate, and volatile-solids fraction are calculated as composition-weighted averages. The composition must total exactly 100%.

## Requirements

- Python 3.9 or newer
- Streamlit
- Pandas

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/shde21/Anaerobic-Digestionmodel.git
   cd Anaerobic-Digestionmodel
   ```

2. Create and activate a virtual environment:

   **Windows PowerShell**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS/Linux**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Run the simulator

```bash
streamlit run app.py
```

Streamlit will open the application in your browser, usually at `http://localhost:8501`.

## Important assumptions

- Biogas yields, methane fractions, decay rates, and volatile-solids fractions are illustrative model inputs defined in `app.py`.
- Energy estimates assume methane has a calorific value of 9.97 kWh/m³.
- LPG, phone-charge, and cooking-hour values are comparison equivalents, not direct measurements.
- This project is intended for educational exploration and preliminary estimation, not engineering design or operational decisions.

## Frontend (3D scroll experience)

`app.py` only serves the page in `static/` full-screen. The page is three.js + GSAP: a procedurally modelled digester you fly through, driven by the real simulation, the ML report numbers and the dataset catalog.

```bash
python build_data.py     # regenerate static/data.json (waste_list from app.py, metrics, ds6 points, catalog)
node check_sim.mjs       # asserts static/sim.js == run_simulation() in app.py
streamlit run app.py
```

Needs internet for three.js, GSAP and fonts (pinned CDN versions). Design plan: `plan/PLAN.md`.

## Project structure

```text
.
├── app.py              # simulator constants + reference sim + Streamlit shell
├── build_data.py       # builds static/data.json from repo files
├── check_sim.mjs       # JS-vs-Python simulation check
├── static/             # index.html, style.css, main.js, digester/results/science/dataviz.js, sim.js
├── src/, run_pipeline.py   # data pipeline
├── models/, reports/       # Gompertz / ANN / PINN
└── plan/PLAN.md
```

## License

No license has been selected for this repository yet.
