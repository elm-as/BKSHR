<div align="center">

# BKSHR - Bike Sharing Demand: Hourly Audit, Day-Ahead Forecasts and Weather Response
### 17,379 Hourly Records of Capital Bikeshare (2011-2012), Seasonal Naive vs Poisson GLM vs LightGBM, Shuffled K-Fold vs Forward Monthly Refits, Casual vs Registered Riders

<br/>

![Data](https://img.shields.io/badge/Data-UCI%20Bike%20Sharing%20(hourly)-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Naive%20%7C%20Poisson%20GLM%20%7C%20LightGBM-0F766E?style=flat-square)
![RMSLE](https://img.shields.io/badge/RMSLE%20forward-0.346-B91C1C?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**How many bikes will be rented tomorrow, hour by hour, and how much does the weather matter? This project audits the hourly file, forecasts demand one day ahead with three models, measures how much a shuffled cross-validation flatters the score, and splits the weather effect between casual and registered riders.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>0.346</h2><sub>RMSLE, LightGBM casual + registered, forward refits</sub></td>
<td align="center"><h2>0.559</h2><sub>RMSLE, same hour last week (naive)</sub></td>
<td align="center"><h2>-15%</h2><sub>error understated by shuffled 5-fold (0.301 vs 0.355)</sub></td>
<td align="center"><h2>27% vs 74%</h2><sub>demand at 6 °C as a share of peak, casual vs registered</sub></td>
<td align="center"><h2>-34% / -31%</h2><sub>light rain effect, casual / registered</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Dictionary & Audit](#data-dictionary--audit)
6. [Models & Hyperparameters](#models--hyperparameters)
7. [Mathematical Formulation](#mathematical-formulation)
8. [Results](#results)
9. [Visual Evidence](#visual-evidence)
10. [Quickstart & Reproduction](#quickstart--reproduction)
11. [Project Structure](#project-structure)
12. [Scientific Conclusion](#scientific-conclusion)
13. [Roadmap](#roadmap)
14. [Author](#author)

---

## Problem & Protocol

A bike-sharing operator rebalances bikes and schedules staff one day in advance. It needs an hourly demand forecast for the next day and an idea of how weather changes it. The data are the **UCI Bike Sharing Dataset** (id 275, Fanaee-T & Gama, 2013): hourly rentals of Capital Bikeshare in Washington D.C. from 1 January 2011 to 31 December 2012, split into casual and registered riders, with calendar and weather fields.

- **Audit first.** Check that casual + registered = total, rebuild the full hourly grid to find hours missing from the file, flag sensor faults, restore physical units.
- **Day-ahead setting.** Features are the calendar, the weather of the hour and the demand 24 h and 168 h earlier. Lags are read on the full grid, so a missing hour stays missing instead of borrowing a neighbour.
- **Three models per target.** Same hour last week (seasonal naive), Poisson GLM with hour × working-day effects, LightGBM with a Poisson objective. Targets: casual, registered and total; the total is also forecast as the sum of the two rider models.
- **Two protocols on the same hours.** Forward expanding-window refits, one per month from July to December 2012, vs shuffled 5-fold over the two years. Both are scored on the same 4,337 hours.
- **Weather what-if.** LightGBM models fitted on data before July 2012 predict the second half of 2012 with every hour set to one temperature or one weather type.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Hourly-Grid Audit** | Full 2011-2012 grid merged with the file | 165 missing hours found, 8 days with system outages of 6+ hours |
| **Sensor Fault** | Humidity of 0 % set to missing | 22 readings from one day with a stuck sensor no longer read as dry air |
| **Gap-Aware Lags** | Lags computed on the grid, not on the row order | A lag never points to the wrong hour after a gap |
| **Protocol Comparison** | Same hours scored with forward refits and shuffled K-fold | Shows the shuffled score is 15% too optimistic for LightGBM |
| **Rider Split** | Separate casual and registered models, summed | Best total forecast and two distinct weather responses |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy` |
| **Models** | `scikit-learn` (`PoissonRegressor`, `StandardScaler`, `KFold`), `lightgbm` |
| **Visualization** | `matplotlib` (300 DPI PNG) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (12 tests: schema, unit restoration, grid gaps and lags, forward splits never look ahead, K-fold partition, scoring, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["hour.csv (17,379 rows)"] --> B["Audit: components, missing hours, humidity 0, heavy rain"]
    B --> C["Full hourly grid, physical units"]
    C --> D["Calendar + weather + 24 h / 168 h lags"]
    D --> E["Naive, Poisson GLM, LightGBM Poisson"]
    E --> F["Forward monthly refits (Jul-Dec 2012)"]
    E --> G["Shuffled 5-fold (same hours scored)"]
    D --> H["Weather what-if per rider type"]
    F --> I["Metrics, results.json, 300 DPI PNGs"]
    G --> I
    H --> I

    style B fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style F fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style G fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
```

### Forward Refit Sequence

```mermaid
sequenceDiagram
    autonumber
    participant H as Hours before month m
    participant M as Model
    participant T as Hours of month m
    H->>M: Fit on every hour before the first day of m
    T->>M: Calendar, weather, demand 24 h and 168 h earlier
    M-->>T: Hourly forecast
    Note over M,T: repeated for July to December 2012, the window grows each month
```

---

## Data Dictionary & Audit

| Column | Meaning |
|---|---|
| `dteday`, `hr` | Date and hour (combined into `timestamp`) |
| `season`, `mnth`, `yr`, `weekday`, `workingday`, `holiday` | Calendar |
| `weathersit` | 1 clear, 2 mist or cloudy, 3 light rain or snow, 4 heavy rain (merged into 3) |
| `temp`, `atemp`, `hum`, `windspeed` | Stored divided by 41, 50, 100 and 67; restored to °C, %, km/h |
| `casual`, `registered`, `cnt` | Rentals by non-members, members, and in total |

| Check | Count | Action |
|---|---:|---|
| casual + registered != cnt | 0 | none needed |
| Hours absent from the file | 165 | left absent; 8 days miss 6+ hours (system outages) |
| Humidity recorded as 0 % | 22 | set to missing (1 day with a stuck sensor) |
| Heavy rain (weathersit = 4) | 3 | merged into light rain or snow |

17,075 hours remain after dropping the first week, which has no 168 h lag.

---

## Models & Hyperparameters

| Model | Settings |
|---|---|
| Seasonal naive | Demand at the same hour one week earlier |
| Poisson GLM | One-hot hour × working day, weekday, month, weather; temperature and its square, humidity, wind, year, holiday, log lags; standardized, `alpha = 1e-4` |
| LightGBM Poisson | 600 trees, learning rate 0.05, 63 leaves, min 20 rows per leaf, 80% row and column subsampling, `weathersit` categorical |

---

## Mathematical Formulation

Poisson GLM for hour $t$:

$$y_t \sim \text{Poisson}(\mu_t), \qquad \log \mu_t = \alpha_{h(t), w(t)} + x_t^\top \beta$$

where $\alpha_{h,w}$ is a separate intercept for each hour of day $h$ and working-day flag $w$. Score:

$$\text{RMSLE} = \sqrt{\frac{1}{n}\sum_t \left(\log(1+\hat y_t) - \log(1+y_t)\right)^2}$$

Weather what-if for rider type $r$ and scenario $s$: $\bar y_r(s) = \frac{1}{n}\sum_t \hat f_r(x_t \mid \text{weather}=s)$, reported relative to clear weather or to the peak over temperatures.

---

## Results

RMSLE on the 4,337 hours of July to December 2012:

| Model | Target | Forward refits | Shuffled 5-fold |
|---|---|---:|---:|
| Seasonal naive | total | 0.559 | 0.559 |
| Poisson GLM | total | 0.379 | 0.369 |
| LightGBM Poisson | total | 0.355 | 0.301 |
| **LightGBM casual + registered** | **total** | **0.346** | 0.296 |
| LightGBM Poisson | casual | 0.497 | 0.464 |
| LightGBM Poisson | registered | 0.358 | 0.303 |

- **LightGBM wins, but by less than K-fold says.** Shuffled folds let the model train on hours from the same days and weeks it is tested on; the forward error is 18% higher (0.355 vs 0.301). The GLM, with fewer degrees of freedom, gains only 3% from shuffling.
- **Splitting by rider type helps.** Summing a casual and a registered model beats a single total model (0.346 vs 0.355), because the two groups follow different hourly and weather patterns.
- **Weather.** With every hour set to 6 °C, casual demand falls to 27% of its peak while registered demand stays at 74%: members commute regardless, visitors ride when it is warm. Light rain removes 34% of casual and 31% of registered rentals. Both curves drop above 32 °C.

---

## Visual Evidence

<p align="center"><img src="images/bkshr_validation_gap.png" width="85%"/></p>
<p align="center"><img src="images/bkshr_hourly_profiles.png" width="95%"/></p>
<p align="center"><img src="images/bkshr_weather_response.png" width="95%"/></p>

Registered riders show two commuting peaks (8 h and 17-18 h) on working days; casual riders follow a single afternoon hump that is larger on weekends.

---

## Quickstart & Reproduction

```powershell
pip install -r requirements.txt
.\run.ps1                       # or: python main.py
python -m pytest -q             # 12 tests
jupyter notebook notebooks/bkshr_bike_demand_study.ipynb
```

The raw file `data/raw/hour.csv` is included (UCI, CC BY 4.0). A full run takes about 3 minutes on a laptop.

---

## Project Structure

```text
BKSHR/
├── main.py                          # pipeline entry point, writes artifacts/results.json
├── data/raw/hour.csv                # UCI Bike Sharing, hourly file
├── src/
│   ├── core/                        # frozen config, contracts
│   ├── ingestion/rental_loader.py   # schema, units, hourly grid, audit
│   ├── features/demand_features.py  # gap-aware lags, GLM design
│   ├── modeling/demand_models.py    # naive, Poisson GLM, LightGBM, forward and K-fold splits
│   ├── evaluation/demand_evaluation.py  # RMSLE/MAE, profiles, weather what-if
│   └── visualization/bkshr_static_figures.py
├── notebooks/bkshr_bike_demand_study.ipynb
├── tests/                           # domain tests + ELMAS.md compliance
└── images/                          # 300 DPI figures
```

---

## Scientific Conclusion

A day-ahead hourly forecast of bike rentals reaches an RMSLE of 0.346 when casual and registered riders are modelled separately with LightGBM and refitted every month, against 0.559 for "same hour last week". The usual shuffled cross-validation would report 0.296 on the same hours, an error understated by about 15%, because it ignores that demand drifts over time (2012 is busier than 2011). Weather matters mostly for casual riders: cold days remove three quarters of them but only a quarter of members. The weather effects come from observed weather used as if it were a perfect forecast, so they are an upper bound on what a real day-ahead system would achieve.

---

## Roadmap

- Replace observed weather with archived weather forecasts to measure the real day-ahead error.
- Station-level data (Capital Bikeshare trip history) for rebalancing decisions.
- Prediction intervals (quantile LightGBM or conformal) for staffing buffers.

---

## Author

**elm-as** · ElmasCore, "From Data to Systems" · part of the [DataScience hub](https://github.com/elm-as/DataScience)

Data: Fanaee-T, H. & Gama, J. (2013). *Event labeling combining ensemble detectors and background knowledge*. UCI Machine Learning Repository, Bike Sharing Dataset (id 275), CC BY 4.0.
