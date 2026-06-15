# EasyJet Fuel Consumption — ML Project

Prediction of total fuel consumption for EasyJet flights using polynomial regression on simulated flight data.

---

## Business context

Fuel represents approximately 25% of an airline's operating costs. Accurate fuel consumption prediction enables optimized fuel loading, directly reducing costs and CO₂ emissions. This project demonstrates how machine learning can be applied to this operational problem using open-source data and a certified aircraft performance model.

---

## Project structure

```
├── 01_dataset_construction.ipynb   # Dataset generation pipeline
├── 02_regression_model.ipynb       # Model training, evaluation and prediction
├── easyjet_fuel_dataset.csv        # Generated dataset (auto-created on first run)
└── README.md
```

---

## Dataset

Since per-flight QAR (Quick Access Recorder) data is proprietary, the dataset was built from two open-source inputs:

- **[OpenFlights](https://openflights.org/data.html)** — real EasyJet routes and aircraft types (2014 snapshot, 1 631 routes after preprocessing)
- **[OpenAP](https://github.com/junzis/openap)** — a certified academic aircraft performance model (TU Delft, 2020) used to simulate fuel consumption from flight physics

| Feature | Description |
|---|---|
| `src_airport` | Departure airport (IATA code) |
| `dst_airport` | Arrival airport (IATA code) |
| `aircraft` | Aircraft type (A319 or A320) |
| `distance_km` | Great-circle distance (Haversine formula) |
| `total_fuel_kg` | **Target** — total fuel consumed (kg) |

### Known limitations

The OpenAP `FlightGenerator` model (WRAP — World Reference Aircraft Performance, TU Delft) presents three limitations documented in notebook 01:

1. **Two fuel plateaus** on routes below ~510 km — reduced sensitivity to distance due to `FlightGenerator` constraints at low cruise altitudes
2. **WRAP model instability** between FL180 and FL250 — produces visible consumption jumps around 380 km (A320) and 450 km (A319)
3. **Routes below 230 km excluded** — climb+descent profile exceeds route distance (6 routes, 0.4% of dataset)

These artefacts are fully documented and their impact is quantified in the model evaluation.

---

## Model

Two independent **degree-2 polynomial regression** models (scikit-learn), one per aircraft type.

### Why polynomial (degree 2)?

The distance-fuel relationship is slightly super-linear due to the **cost of weight** effect (IATA, 2024): longer routes require more fuel to be loaded, which increases takeoff mass, which increases consumption — a self-compounding phenomenon. A quadratic term captures this without overfitting.

### Why two separate models?

A single model with aircraft type as a binary variable would assume identical slopes for both aircraft. Separate models allow each aircraft to have its own distance-fuel relationship, which is physically more accurate.

### Results

| Aircraft | R² | RMSE |
|---|---|---|
| A320 | 0.9999 | 41 kg |
| A319 | 0.9999 | 26 kg |

Residuals analysis confirms that model performance is substantially better in the reliable range (≥ 510 km), where simulation data is physically consistent.

---

## Usage

### Requirements

```bash
pip install openap pandas numpy scikit-learn matplotlib tqdm
```

### Run

1. Open and run `01_dataset_construction.ipynb` — generates `easyjet_fuel_dataset.csv` (~60 min on first run, cached on subsequent runs)
2. Open and run `02_regression_model.ipynb` — trains models, evaluates performance, and enables route prediction

### Predict fuel for a new route

In notebook 02, section 7.2, edit the three variables and run the cell:

```python
SRC_AIRPORT = "LGW"   # Departure airport IATA code
DST_AIRPORT = "DXB"   # Arrival airport IATA code
AIRCRAFT    = "A320"  # 'A319' or 'A320'
```

The function validates the route distance against aircraft range limits, computes fuel consumption, and flags whether the prediction falls in the reliable range (≥ 510 km).

---

## Data sources

- OpenFlights route and airport data — https://openflights.org/data.html
- OpenAP aircraft performance model — https://github.com/junzis/openap
- IATA Fuel Efficiency — https://www.iata.org/en/programs/ops-infra/fuel/
- OpenAirlines, Cost of Weight — https://openairlines.com

