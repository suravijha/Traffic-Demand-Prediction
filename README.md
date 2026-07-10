# Traffic Demand Forecasting Pipeline

A two-stage gradient boosting pipeline that predicts hyperlocal traffic demand from location, time, weather, and road-infrastructure data. Many test-set locations have no historical demand data at all, so the pipeline first generates its own pseudo-labels for those locations, then trains a final ensemble on the enriched data.

## How It Works

**Stage 1:** Train a LightGBM model on the original training data and use it to predict demand for every row in the test set. These predictions are saved as `pseudo.csv` and treated as "pseudo-labels" — stand-in demand values for locations that were otherwise a blank slate.

**Stage 2:** Combine the real training data with the pseudo-labeled test data, then recalculate all location-based statistics (like average historical demand per geohash) on this larger combined dataset. Now even previously-unseen test locations have real-looking demand history to learn from. Three models — LightGBM, XGBoost, and CatBoost — are trained on this enriched data and their predictions are blended into `submission.csv`.

## Feature Engineering

### Spatial Features
Raw locations come in as `geohash` strings, which aren't directly usable by a model, so they're decoded into coordinates and clustered into neighborhoods:

- `lat`, `lon` — decoded from `geohash` using `pygeohash`
- `lat_plus_lon`, `lat_minus_lon` — diagonal coordinate sums/differences, which sometimes correlate with demand better than raw lat/lon alone (e.g. capturing a city laid out along a diagonal corridor)
- `district_cluster` — `KMeans` grouping of coordinates into 30 broad neighborhoods, giving the model a coarser "which part of town" signal in addition to exact coordinates

### Target Encoding (Historical Demand Stats)
These features tell the model "how busy has this specific spot historically been," which is one of the strongest predictors available — but only for locations seen in training:

- `geo_mean`, `geo_median`, `geo_std` — mean, median, and standard deviation of demand per geohash (`geo_max` is also computed, but only used in Stage 1)
- `district_mean` — average demand per district cluster, used as a fallback signal at a coarser level than individual geohash
- Locations with no history are imputed with the global mean/median rather than left blank
- In Stage 2 these statistics are recalculated using the combined train + pseudo-labeled dataset, so unseen test locations pick up real (pseudo) demand history instead of falling back to a global average

### Temporal Features
The raw `HH:MM` timestamp is broken down into components that better expose daily demand patterns:

- `hour`, `minute` — parsed directly from the timestamp string
- `time_of_day_min` — minutes since midnight, a single continuous measure of time of day
- `hour_sin`, `hour_cos` — sine/cosine encoding of hour, so the model sees hour 23 and hour 0 as close together instead of far apart (a plain integer hour would treat them as almost a full day apart)
- `is_peak` — flag for rush hours (7–9 AM, 5–7 PM), when demand tends to spike
- `is_night` — flag for late-night/early-morning hours (≤5 or ≥22), when demand tends to be low

### Categorical Features
String fields are cleaned and encoded so tree models can split on them directly:

- `RoadType` — mapped to an ordinal scale (`Residential=0`, `Street=1`, `Highway=2`) since road capacity roughly increases in that order; missing values filled with the most common category
- `Weather` — kept as a native category type and passed straight to the model, since LightGBM/CatBoost can split on categories without needing them numerically encoded
- `Temperature` — missing values filled with the median temperature for that row's weather condition, rather than an overall median, since temperature is strongly tied to weather type
- `LargeVehicles`, `Landmarks` — converted to simple binary flags

### Feature Crosses
Multiplying two related features together can expose interaction effects that neither feature captures alone:

- `lanes_x_road` = `NumberofLanes × RoadType` — a wide highway behaves very differently from a wide residential street, so this scales lane count by road class
- `lanes_x_peak` = `NumberofLanes × is_peak` — captures whether high-capacity roads specifically get busier during rush hour
- `vehicles_x_lanes` = `LargeVehicles × NumberofLanes` — flags multi-lane roads that also allow large/freight vehicles, a combination that can affect traffic flow differently than either factor alone

`geohash`, `Weather`, and `district_cluster` are cast to native `category` dtype so LightGBM, XGBoost, and CatBoost can all handle them without one-hot encoding.

## Modeling Details

**Target transform:** Demand is log-transformed with `np.log1p` before training and converted back with `np.expm1` afterward. Demand data tends to have a long tail (rare huge spikes from accidents or events), and training directly on that raw scale would let a handful of extreme values dominate the loss — the log transform compresses those spikes down to a more normal-looking distribution.

**Loss function:** All LightGBM models use `objective='huber'`. Huber loss behaves like squared error for small mistakes but switches to something closer to absolute error for large ones, so a few extreme outliers don't distort training the way plain MSE would.

| Model | Stage(s) | Key Hyperparameters |
|---|---|---|
| LightGBM | 1 & 2 | `objective='huber'`, `n_estimators=3000/2500`, `learning_rate=0.03`, `num_leaves=127`, `max_depth=9`, `subsample=0.85`, `colsample_bytree=0.8`, early stopping at 150 rounds |
| XGBoost | 2 | `n_estimators=2500`, `learning_rate=0.03`, `max_depth=8`, `tree_method='hist'`, `enable_categorical=True`, early stopping at 150 rounds |
| CatBoost | 2 | `iterations=2500`, `learning_rate=0.03`, `depth=8`, `subsample=0.85`, native `cat_features`, `use_best_model=True` |

A low `learning_rate` (0.03) paired with a high `n_estimators` (2500–3000) and early stopping lets each model take small, careful steps and stop as soon as validation performance stops improving, which tends to generalize better than a few large steps.

**Cross-validation:** Both stages use 10-fold `KFold(shuffle=True)`. Stage 1 repeats the full 10-fold loop across 2 random seeds (42 and 2024) and averages all 20 resulting models — this extra seed-blending step matters because Stage 1's only job is to produce the most reliable pseudo-labels possible, since any noise there would carry through to Stage 2. Stage 2 uses a single seed, since prediction diversity already comes from combining three different model families instead of resampling folds.

**Blending:** The final prediction is a weighted average: `0.4 × LightGBM + 0.4 × CatBoost + 0.2 × XGBoost`, clipped to `[0, 1]` to keep predictions within a valid demand range. LightGBM and CatBoost get the highest weight because they handle high-cardinality categorical features like `geohash` natively and tend to be the most stable of the three; XGBoost is included at a lower weight purely for the diversity it adds, since its errors are only partially correlated with the other two models.

## Requirements

```
pandas
numpy
lightgbm
xgboost
catboost
scikit-learn
pygeohash
```