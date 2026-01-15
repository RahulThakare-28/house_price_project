#  House Price Prediction Project

A complete **end-to-end Machine Learning project** that predicts house prices based on user-provided features.
This repository demonstrates **industry-standard ML engineering practices**, including modular code, pipelines, model persistence, and a Streamlit-based user interface.

---

##  Project Overview

The goal of this project is to build a regression model that can accurately predict house prices using both numerical and categorical features. The project follows a **production-style workflow**, not a notebook-only approach.

Key highlights:

* Modular and scalable project structure
* Proper preprocessing using `sklearn` Pipelines
* Model comparison and selection
* Model persistence with `joblib`
* Inference pipeline
* Interactive Streamlit GUI

---

##  Project Architecture

```
User (Browser)
     │
     ▼
Streamlit App (app.py)
     │
     ▼
Inference Pipeline (src/inference.py)
     │
     ▼
Saved ML Pipeline (models/best_model.joblib)
     │
     ▼
Preprocessing (Encoding + Scaling)
     │
     ▼
Regression Model (Linear / Ridge / Lasso)
     │
     ▼
Predicted House Price
```
---

##  ML Workflow

1. **Data Loading**
   Dataset is loaded using a dedicated data loader module.

2. **Preprocessing**

   * Numerical features → StandardScaler
   * Categorical features → OneHotEncoder
   * Combined using `ColumnTransformer`

3. **Model Training & Comparison**
   Trained models:

   * Linear Regression
   * Ridge Regression
   * Lasso Regression

4. **Model Evaluation**
   Metrics used:

   * RMSE
   * R² Score

5. **Best Model Selection**
   Best model selected based on R² score.

6. **Model Persistence**
   Entire preprocessing + model pipeline saved using `joblib`.

7. **Inference**
   Raw user input → DataFrame → Pipeline → Prediction

8. **User Interface**
   Streamlit GUI collects inputs and displays predicted price.

---


##  How to Run the Project

### 1️ Clone the Repository

```bash
git clone <repository-url>
cd house_price_project
```

### 2️ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️ Train the Model

```bash
python main.py
```

### 4️ Run Streamlit App

```bash
streamlit run app.py
```


![Project Demo](demo_test.png)



