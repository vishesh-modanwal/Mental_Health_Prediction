#  MindWell AI – Mental Health Score Prediction using Machine Learning

 

---

## 📌 Project Overview

Mental health has become an important concern among students due to increasing academic pressure, excessive social media usage, and lifestyle changes.

**MindWell AI** is an end-to-end Machine Learning project that predicts a student's **Mental Health Score** based on multiple behavioral and lifestyle factors.

The project covers the complete machine learning lifecycle:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Data Preprocessing
- Model Training
- Hyperparameter Tuning
- Model Evaluation
- Streamlit Web Application Deployment

---

# 🚀 Features

- 📊 Interactive Dashboard
- 🤖 Real-Time Mental Health Score Prediction
- 📈 Exploratory Data Analysis (EDA)
- 📉 Model Performance Dashboard
- ⚙️ Complete Machine Learning Pipeline
- 🎨 Modern Streamlit User Interface
- 📋 Interactive Data Visualization using Plotly
- 🧠 Pipeline-based Prediction System

---

#  Project Structure

```
Mental_Health_Predictor/
│
├── app.py
├── dataset/
│   └── Student Social Media And Mental Health Impact.csv
│
├── models/
│   └── knn_model.pkl
│
├── assets/
│   ├── mindset.png
│   
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

#  Dataset Information

The dataset contains student information related to:

- Age
- Gender
- Academic Level
- Study Hours
- Sleep Hours
- Physical Activity
- Daily Social Media Usage
- Daily Unlocks
- Most Used Platform
- Purpose of Social Media
- Stress Level
- Country Group

###  Target Variable

- Mental Health Score

---

#  Machine Learning Workflow

```text
Dataset
    │
    ▼
Data Cleaning
    │
    ▼
Exploratory Data Analysis
    │
    ▼
Feature Engineering
    │
    ▼
Data Preprocessing
    │
    ▼
Model Training
    │
    ▼
Hyperparameter Tuning
    │
    ▼
Model Evaluation
    │
    ▼
Streamlit Deployment
```

---

#  Models Evaluated

Multiple machine learning regression models were trained and compared.

| Model | Performance |
|--------|------------|
| Linear Regression | ~72% R² |
| Random Forest Regressor | ~88–88.7% R² |
| XGBoost Regressor | ~88% R² |
|  Tuned KNN Regressor | **~91.1% R²** |

---

#  Why KNN?

Several machine learning regression algorithms were evaluated before selecting the final model.

The following models were tested:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor
- K-Nearest Neighbors (KNN) Regressor

### Performance Comparison

- Linear Regression achieved an R² score of approximately **72%**.
- Random Forest Regressor achieved an R² score between **88% and 88.7%**.
- XGBoost Regressor produced performance similar to Random Forest.
- The **Tuned KNN Regressor** achieved the highest R² score of approximately **91.1%**.

Based on these results, the **Tuned KNN Regressor** was selected as the final model because it provided the best predictive performance on this dataset.

### Why KNN Performed Better

- Predictions are based on finding the most similar neighboring data points.
- Requires minimal setup compared to many regression algorithms.
- Only a few important hyperparameters need tuning:
  - Number of Neighbors (K)
  - Distance Metric
  - Weight Strategy
- Hyperparameter tuning using **RandomizedSearchCV** further improved model performance.

### Final Model Configuration

- Algorithm: KNeighborsRegressor
- Neighbors (K): 2
- Distance Metric: Manhattan
- Weights: Distance

---

#  Streamlit Dashboard

The application consists of five interactive sections.

###  Home

- Project Overview
- Dataset Summary
- Technology Stack
- Features

---

###  Dashboard

Interactive visualizations including:

- Age Distribution
- Gender Distribution
- Country Distribution
- Sleep Hours Analysis
- Social Media Usage
- Stress Level Analysis
- Correlation Heatmap

---

###  Prediction

Users can enter student information to predict the Mental Health Score instantly using the trained machine learning pipeline.

---

###  Model Performance

Displays:

- Pipeline Architecture
- Data Preprocessing Steps
- Model Hyperparameters
- Performance Metrics
- Model Selection Justification

---

###  About

Contains:

- Project Description
- Technology Stack
- Dataset Information
- Developer Information
- Future Improvements

---

#  Technology Stack

### Programming

- Python

### Data Analysis

- Pandas
- NumPy

### Machine Learning

- Scikit-Learn

### Visualization

- Plotly

### Web Application

- Streamlit

### Model Serialization

- Joblib


---

#  Future Improvements


- Prediction History
- Explainable AI (SHAP)
- PDF Report Export

---

#  Disclaimer

This application is developed for educational and research purposes only.

The predicted Mental Health Score should not be considered a medical diagnosis or professional healthcare advice.

---

#  Author

**Vishesh Kumar Modanwal**

AI • Machine Learning • Data Analytics Enthusiast

GitHub: https://github.com/vishesh-modanwal/

LinkedIn: https://www.linkedin.com/in/vishesh-kr-modanwal-b7363a31b/
---

##  Support

If you found this project useful, consider giving it a  on GitHub.

It helps support the project and motivates future development.