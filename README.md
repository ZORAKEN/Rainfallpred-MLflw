<img width="716" height="899" alt="Screenshot 2026-08-23 191527" src="https://github.com/user-attachments/assets/54b747e0-aaf0-4f34-9ef3-25fdc8295ed8" />
# Rainfallpred-MLflw
Absolutely. Based on your **Rainfall Prediction Using Python & MLflow notebook**, your Flask app, and the workflow we just got running, here is a polished, detailed `README.md` you can use for **`Rainfallpred-MLflw`**.

I’ve kept the README grounded in what your project actually does: data cleaning, EDA, class balancing through downsampling, Random Forest + GridSearchCV, MLflow tracking/model registration, and Flask deployment. Your notebook confirms those steps and the MLflow experiment/model names. 

---

# 🌧️ Rainfallpred-MLflw

### Rainfall Prediction using Machine Learning, MLflow & Flask

A machine-learning web application that predicts whether rainfall is expected based on weather conditions such as atmospheric pressure, dew point, humidity, cloud cover, sunshine, wind direction, and wind speed.

The project combines **data analysis, machine learning, experiment tracking with MLflow, model registry, and Flask deployment** into an end-to-end ML workflow.

---

## 📌 Project Overview

Weather data can be used to identify patterns associated with rainfall. This project builds a binary classification model that predicts:

```text
1 → Rainfall
0 → No Rainfall
```

The workflow starts with raw rainfall/weather data, performs preprocessing and exploratory data analysis, handles class imbalance, trains and tunes a Random Forest classifier, evaluates the model, tracks the experiment using MLflow, registers the trained model, and finally exposes the model through a Flask web application.

### End-to-end workflow

```text
Raw Weather Data
       │
       ▼
Data Cleaning
       │
       ▼
Exploratory Data Analysis
       │
       ▼
Feature Selection
       │
       ▼
Class Imbalance Handling
       │
       ▼
Train / Test Split
       │
       ▼
Random Forest Classifier
       │
       ▼
GridSearchCV Hyperparameter Tuning
       │
       ▼
Model Evaluation
       │
       ▼
MLflow Experiment Tracking
       │
       ▼
MLflow Model Registry
       │
       ▼
Production / Champion Model
       │
       ▼
Flask Web Application
       │
       ▼
Rainfall Prediction 🌧️
```

---

# ✨ Features

* 📊 Exploratory Data Analysis
* 🧹 Missing-value handling
* 🔄 Categorical target encoding
* ⚖️ Class-imbalance handling through downsampling
* 📈 Correlation analysis
* 📦 Outlier visualization
* 🌲 Random Forest classification
* 🔍 Hyperparameter tuning using `GridSearchCV`
* 🔁 5-fold cross-validation
* 📋 Classification report
* 🎯 Accuracy and confusion matrix evaluation
* 🧪 MLflow experiment tracking
* 📦 MLflow model logging
* 🗂️ MLflow model registry
* 🏆 Production/champion model workflow
* 🌐 Flask prediction API/web interface
* 🎨 Bootstrap-based frontend

---

# 🛠️ Tech Stack

| Technology       | Purpose                                |
| ---------------- | -------------------------------------- |
| Python           | Core programming language              |
| Pandas           | Data manipulation                      |
| NumPy            | Numerical operations                   |
| Scikit-learn     | Machine learning                       |
| Matplotlib       | Visualization                          |
| Seaborn          | Exploratory data analysis              |
| MLflow           | Experiment tracking & model management |
| Flask            | Web application                        |
| Bootstrap        | Frontend styling                       |
| Jupyter Notebook | Model development                      |
| VS Code          | Development environment                |

---

# 📂 Project Structure

```text
Rainfallpred-MLflw/
│
├── app.py
│
├── Rainfall.csv
│
├── Rainfall Prediction Using Python & MLFLOW(2).ipynb
│
├── templates/
│   └── index.html
│
└── README.md
```

### `app.py`

The Flask application responsible for:

* Loading the registered MLflow model
* Receiving user weather inputs
* Sending the inputs to the model
* Returning the prediction to the web interface

The application uses the registered production model through the MLflow model URI:

```text
models:/rainfall-prediction-production@champion
```

---

### `templates/index.html`

The frontend interface where users enter weather information.

The form collects:

* Pressure
* Dewpoint
* Humidity
* Cloud
* Sunshine
* Wind Direction
* Wind Speed

The form sends these values to the Flask `/predict` endpoint.

---

### `Rainfall.csv`

The weather dataset used for analysis and model development.

---

### `Rainfall Prediction Using Python & MLFLOW(2).ipynb`

The main machine-learning notebook containing:

1. Data loading
2. Data cleaning
3. Exploratory data analysis
4. Feature preparation
5. Class balancing
6. Model training
7. Hyperparameter tuning
8. Model evaluation
9. MLflow tracking
10. Model registration
11. Model loading and prediction

---

# 📊 Dataset & Preprocessing

The dataset is loaded using Pandas:

```python
df = pd.read_csv("Rainfall.csv")
```

The notebook cleans the column names and removes the `day` column.

### Missing values

Missing wind-direction values are filled using the mode:

```python
df['winddirection'] = df['winddirection'].fillna(
    df['winddirection'].mode()[0]
)
```

Missing wind-speed values are filled using the median:

```python
df['windspeed'] = df['windspeed'].fillna(
    df['windspeed'].median()
)
```

### Target encoding

The rainfall target is converted from categorical values to binary values:

```python
df['rainfall'] = df['rainfall'].map({
    "yes": 1,
    "no": 0
})
```

Therefore:

```text
yes → 1
no  → 0
```

---

# 🔎 Exploratory Data Analysis

The notebook performs several EDA steps.

### Distribution analysis

Histograms with KDE are used to inspect the distributions of weather variables.

Variables examined include:

```text
pressure
maxtemp
temparature
mintemp
dewpoint
humidity
cloud
sunshine
winddirection
windspeed
```

### Rainfall distribution

A count plot is used to examine the distribution of the rainfall target.

### Correlation analysis

A correlation matrix is generated to understand relationships between numerical variables.

### Outlier analysis

Box plots are used to inspect potential outliers.

---

# 🧹 Feature Selection

The notebook removes:

```text
maxtemp
temparature
mintemp
```

from the modeling dataset.

The remaining weather variables are used as predictors.

The model input features used by the Flask application are:

```text
pressure
dewpoint
humidity
cloud
sunshine
winddirection
windspeed
```

---

# ⚖️ Handling Class Imbalance

The notebook addresses class imbalance through **downsampling**.

The majority and minority classes are separated:

```python
df_majority = df[df['rainfall'] == 1]
df_minority = df[df['rainfall'] == 0]
```

The majority class is then randomly downsampled to the size of the minority class.

The resulting dataset is shuffled before training.

This creates a more balanced training dataset.

---

# 🌲 Machine Learning Model

The project uses:

## Random Forest Classifier

```python
RandomForestClassifier(random_state=42)
```

Random Forest is an ensemble learning algorithm that combines multiple decision trees to perform classification.

---

# 🔍 Hyperparameter Optimization

`GridSearchCV` is used to search for a good combination of Random Forest hyperparameters.

The search includes:

```python
param_grid_rf = {
    "n_estimators": [50, 100, 200],
    "max_features": ["sqrt", "log2"],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}
```

The model is optimized using **5-fold cross-validation**:

```python
GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid_rf,
    cv=5,
    n_jobs=-1,
    verbose=2
)
```

The best estimator is then extracted:

```python
best_rf_model = grid_search_rf.best_estimator_
```

---

# 📈 Model Evaluation

The model is evaluated on the test set using:

### Accuracy

```python
accuracy_score(y_test, y_pred)
```

### Confusion Matrix

```python
confusion_matrix(y_test, y_pred)
```

### Classification Report

```python
classification_report(
    y_test,
    y_pred,
    output_dict=True
)
```

### Cross-validation

The best Random Forest model is also evaluated using 5-fold cross-validation:

```python
cv_scores = cross_val_score(
    best_rf_model,
    X_train,
    y_train,
    cv=5
)
```

The average cross-validation score is calculated using:

```python
np.mean(cv_scores)
```

**Note:** The README intentionally does not claim a specific accuracy because the notebook source provided here does not establish a final verified metric value.

---

# 🧪 MLflow Integration

MLflow is used to manage the machine-learning lifecycle.

The project creates/uses the experiment:

```text
Rainfall1
```

The tracking server is configured as:

```text
http://127.0.0.1:5000/
```

The notebook logs:

### Model parameters

```python
mlflow.log_params(grid_search_rf.best_params_)
```

### Model metrics

The following metrics are tracked:

```text
accuracy
recall_class_0
recall_class_1
f1_score_macro
```

### Model artifact

The Random Forest model is logged as:

```text
Random Forest Model Data
```

The notebook's MLflow workflow uses `mlflow.start_run()` and logs the optimized Random Forest model together with its parameters and evaluation metrics. 

---

# 🗂️ MLflow Model Registry

The trained model is registered in MLflow under:

```text
Random Forest Model Data
```

The project then uses a production model:

```text
rainfall-prediction-production
```

The final Flask application loads the production model using the `champion` alias:

```text
models:/rainfall-prediction-production@champion
```

This makes it possible to separate model development from the model currently being served by the application.

---

# 🌐 Flask Web Application

The trained model is deployed through Flask.

Start the application with:

```bash
python app.py
```

The application runs on:

```text
http://127.0.0.1:8080
```

Open the address in your browser.

---

# 🖥️ Using the Web Application

The interface provides input fields for:

| Input          | Description           |
| -------------- | --------------------- |
| Pressure       | Atmospheric pressure  |
| Dewpoint       | Dew point temperature |
| Humidity       | Atmospheric humidity  |
| Cloud          | Cloud coverage        |
| Sunshine       | Sunshine duration     |
| Wind Direction | Wind direction        |
| Wind Speed     | Wind speed            |

After entering the values:

1. Click **Predict**
2. Flask receives the form data
3. The values are passed to the MLflow model
4. The model generates a prediction
5. The prediction is displayed on the page

The result is presented as either:

```text
Rainfall
```

or:

```text
No Rainfall
```

---

# 🚀 Installation & Setup

## 1. Clone the repository

```bash
git clone https://github.com/<YOUR-USERNAME>/Rainfallpred-MLflw.git
```

Navigate into the project:

```bash
cd Rainfallpred-MLflw
```

---

## 2. Install dependencies

```bash
pip install flask pandas numpy scikit-learn matplotlib seaborn mlflow
```

Alternatively, create a `requirements.txt` and install:

```bash
pip install -r requirements.txt
```

---

# 🧪 Start MLflow

Start the MLflow server:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Keep this terminal running.

MLflow UI:

```text
http://127.0.0.1:5000
```

---

# 🧠 Train & Register the Model

Open:

```text
Rainfall Prediction Using Python & MLFLOW(2).ipynb
```

Run the notebook in sequence.

The important order is:

```text
Load dataset
   ↓
Clean data
   ↓
EDA
   ↓
Balance classes
   ↓
Train/test split
   ↓
Random Forest
   ↓
GridSearchCV
   ↓
Evaluate model
   ↓
Log model to MLflow
   ↓
Register model
   ↓
Set production/champion model
```

**Important:** Run the notebook cells in order because later cells depend on variables created earlier, such as `best_rf_model`, `X_train`, `X_test`, and `report_dict`.

---

# ▶️ Run Flask

After the MLflow model has been registered and the `champion` alias is available:

```bash
python app.py
```

You should see:

```text
* Running on http://127.0.0.1:8080
```

Then visit:

```text
http://127.0.0.1:8080
```

# 📸 Application

The project includes a web interface where weather parameters can be entered and a rainfall prediction returned.

**Example workflow:**

```text
User enters weather data
          ↓
       Predict
          ↓
      Flask /predict
          ↓
   MLflow registered model
          ↓
    Random Forest model
          ↓
    Prediction returned
          ↓
   Display result in UI
```

---

# 📚 Project Workflow Summary

```text
                ┌───────────────────┐
                │   Rainfall.csv    │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Data Preprocessing │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │       EDA         │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Class Balancing   │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │  Random Forest    │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │   GridSearchCV    │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Model Evaluation  │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │      MLflow       │
                │ Experiment Track  │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │  Model Registry   │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Champion Model    │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Flask Application  │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Rainfall Result   │
                └───────────────────┘
```


