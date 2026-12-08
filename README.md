# Bike Sharing Demand Prediction

**VOIS DIY Project | Artificial Intelligence / Machine Learning**

## Problem statement
Predict the number of bicycles rented from Seoul's bike-sharing system during a given hour using weather, time, season, holiday and operating-day information. The goal is to support bike allocation and improve operational efficiency.

## Dataset
- 8,760 hourly records; 14 original columns
- Date range: 2017-12-01 to 2018-11-30
- Target: `Rented Bike Count`
- Missing values: 0; duplicate rows: 0
- Mean hourly demand: 704.6; maximum: 3556

## Workflow
1. Inspect data quality; parse date (day-first).
2. Engineer year, month, day, weekday and weekend features.
3. Chronological 80/20 train-test split (no random shuffle).
4. Median imputation for numeric fields; one-hot encoding for categorical fields.
5. Compare Ridge Regression, Random Forest, Extra Trees and Gradient Boosting.
6. Evaluate with MAE, RMSE and R².

## Results
Best model: **Extra Trees**

            Model        MAE       RMSE       R2
      Extra Trees 169.755817 241.673369 0.844738
    Random Forest 222.244202 318.551940 0.730245
Gradient Boosting 254.053331 371.225976 0.633659
 Ridge Regression 289.629309 417.659132 0.536284

The test set is the final 20% of the ordered observations, from 2018-09-19 to 2018-11-30. Results are specific to this split.

## Key observations
- Average demand peaks at 18:00 (1502.9 rentals on average).
- Highest average demand season: Summer.
- `Functioning Day` is an important operational input; non-functioning days can have zero rentals.

## End users
Bike-sharing operators, fleet and station managers, urban mobility planners and transport analytics teams.

## Repository structure
```text
Bike-Sharing-Demand-Prediction/
├── data/
├── models/
├── notebooks/
├── outputs/
├── README.md
├── requirements.txt
└── .gitignore
```

## Run locally
The notebook trains the selected pipeline and saves `best_bike_demand_model.joblib` in the notebook working directory. Large model binaries are not included in this source submission; regenerate them by running the notebook.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Bike_Sharing_Demand_Prediction.ipynb
```

## Future scope
Integrate real-time weather, traffic and event data; extend to station-level forecasting; test on additional years; monitor model drift and retrain periodically.
