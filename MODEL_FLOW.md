# Electricity Theft Detection: End-to-End Model Flow

## 1. Project Flow Overview
This project has two main ML flows:

1. Training flow (`src/train_models.py`)
2. Prediction flow (`app.py` -> Prediction Dashboard)

The app supports:
- Running prediction using uploaded data
- Generating a sample dataset and executing full train + predict in one click

---

## 2. Data Input Flow
### Source options
1. Default dataset for app overview pages:
- `data/sgcc_data.csv`
- `data/labels.csv`

2. Prediction Dashboard custom run:
- Upload a new consumption CSV
- Optionally upload a labels CSV (if label is not inside dataset)

### Label detection logic
Target label is picked in this order:
1. `label` column in uploaded dataset
2. `FLAG` column in uploaded dataset
3. Uploaded labels file: `label`
4. Uploaded labels file: `FLAG`
5. First column of uploaded labels file

If no label is found or row counts mismatch, training/prediction is blocked with an error.

---

## 3. Feature Engineering Flow (`src/feature_engineering.py`)
The `create_features(data)` function:

1. Keeps only numeric columns.
2. Removes non-consumption/leakage columns if present:
- `FLAG`
- `CONS_NO`
- `LABEL`
3. Builds statistical features per user:
- `mean_usage`
- `std_usage`
- `max_usage`
- `min_usage`
- `median_usage`
- `zero_days`
- `max_drop`
- `max_rise`
4. Fills missing feature values with `0`.

Output: a clean feature matrix used for training and prediction.

---

## 4. Training Flow (`src/train_models.py`)
Function: `train_models(X, y)`

### Step-by-step
1. Normalize labels (`_normalize_labels`):
- Accepts `Series` or `DataFrame`
- Resolves `label`/`FLAG` safely

2. Balance classes (`balance_data`):
- Combine features + target
- Split into class `0` (normal) and class `1` (theft)
- Downsample both classes to the same count
- Shuffle balanced dataset

3. Scale features:
- `StandardScaler().fit_transform(...)`

4. Reduce dimensions:
- PCA with `n_components = min(5, n_features, n_samples)`

5. Train/test split:
- `test_size=0.2`
- `random_state=42`
- `stratify=y`

6. Train models:
- KNN (`n_neighbors=5`)
- Decision Tree
- Naive Bayes
- Logistic Regression
- Random Forest (`class_weight="balanced"`)
- Perceptron

7. Evaluate each model on test split:
- Accuracy
- Precision
- Recall
- F1 Score
- Classification report

8. Select best model:
- Highest **F1 Score** wins

9. Save artifacts:
- `models/best_model.pkl`
- `models/scaler.pkl`
- `models/pca.pkl`

10. Return:
- DataFrame of all model metrics

---

## 5. Prediction Flow in Dashboard (`app.py`)
Shared execution function: `run_training_and_prediction(input_data, target)`

### Internal execution sequence
1. Create features from `input_data`
2. Train models using `train_models(features, target)`
3. Load newly saved best model + scaler + PCA
4. Transform features:
- Scale using saved scaler
- PCA transform using saved PCA
5. Predict using saved best model
6. Build output table with:
- `Actual`
- `Prediction`
- `Prediction_Label` (`0 -> Normal User`, `1 -> Electricity Theft`)
7. Show:
- User count, predicted normal, predicted theft
- Full training results table (all models)
- Prediction output preview
- Prediction distribution chart

---

## 6. How “Prediction Dashboard” Runs
### Option 1: Generate Sample Dataset And Execute
1. Randomly sample rows from base dataset (`RANDOM_STATE=42`)
2. Pull matching labels from `data/labels.csv`
3. Run full train + predict pipeline
4. Display training performance + prediction output

### Option 2: Upload Your Dataset
1. Read uploaded data and labels
2. Validate labels
3. Run full train + predict pipeline
4. Display training performance + prediction output

---

## 7. Why Predictions Can Change Between Runs
Predictions can vary due to:
1. Different uploaded dataset distributions
2. Class balancing/downsampling in training
3. Train/test split effects
4. Different “best model” chosen by F1 on that run

---

## 8. Key Files and Responsibilities
1. `app.py`: UI, execution flow, train+predict orchestration
2. `src/feature_engineering.py`: feature creation
3. `src/train_models.py`: balancing, training, evaluation, model selection, artifact saving
4. `models/*.pkl`: trained inference artifacts
5. `outputs/model_results.csv`: model comparison results used in Model Results page
