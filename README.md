# Diabetes Mellitus Prediction Using XGBoost

## Project Overview

Diabetes Mellitus Prediction is a machine learning project developed to explore the application of predictive analytics in identifying potential diabetes risk based on health, lifestyle, and demographic indicators.

The project uses the **XGBoost (Extreme Gradient Boosting) classification algorithm** to analyse patient-related attributes and predict the likelihood of diabetes. A web-based interface built using **Streamlit** allows users to enter relevant health information and obtain a model-generated prediction.

The project also incorporates exploratory data analysis, data preprocessing, model evaluation, and feature importance visualization to understand the dataset and examine the factors influencing predictions.

## Objectives

- Develop a machine learning model for binary diabetes classification.
- Analyse health-related, lifestyle, and demographic attributes associated with diabetes.
- Apply data preprocessing techniques to prepare the dataset for model training.
- Implement an XGBoost classifier for predictive analysis.
- Evaluate model performance using classification metrics and a confusion matrix.
- Develop an interactive Streamlit application for user input and prediction.
- Visualize important features influencing the model's predictions.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | XGBoost, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Web Framework | Streamlit |
| Model Persistence | Pickle |
| Development Environment | Jupyter Notebook, VS Code |

## Dataset

The project uses a diabetes health indicators dataset containing health-related and demographic information.

The dataset includes attributes such as:

- High Blood Pressure (HighBP)
- High Cholesterol (HighChol)
- Cholesterol Check (CholCheck)
- Body Mass Index (BMI)
- Smoking Status (Smoker)
- Physical Activity (PhysActivity)
- Fruit and Vegetable Consumption
- General Health (GenHlth)
- Physical and Mental Health
- History of Stroke and Heart Disease
- Age, Education, and Income

**Target Variable:** `Diabetes_binary`

The target variable represents a binary classification problem, where the model predicts one of two classes.

*Note: The dataset is not included in this repository. Users must obtain the dataset from its original source and place the CSV file in the project directory.*

## Methodology

### 1. Data Preprocessing

The dataset is loaded using Pandas and prepared for model training.

Preprocessing steps include:
- Separating independent features and the target variable.
- Handling missing numerical values using mean imputation.
- Handling missing target values using mode imputation.
- Dividing the dataset into training and testing subsets.
- Using stratified sampling to preserve the target-class distribution across the split.

### 2. Model Development

The project uses **XGBoost Classifier**, an ensemble learning algorithm based on gradient-boosted decision trees.

The model is configured with the following parameters:

| Parameter | Value |
|---|---:|
| Objective | binary:logistic |
| Evaluation Metric | logloss |
| Number of Estimators | 300 |
| Maximum Depth | 5 |
| Learning Rate | 0.1 |
| Subsample | 0.8 |
| Column Sample by Tree | 0.8 |
| Random State | 42 |

XGBoost was selected for its gradient boosting approach, ability to model complex feature relationships, and effectiveness in classification tasks.

### 3. Model Evaluation

The trained model is evaluated using a separate testing dataset.

The evaluation includes:
- Accuracy Score
- Confusion Matrix
- Prediction Probabilities
- Feature Importance Visualization

These evaluation methods help examine the model's classification performance and identify features contributing to its predictions.

### 4. Streamlit Web Application

A user-friendly interface is developed using Streamlit.

The application organizes user inputs into four sections:

- **Health Metrics:** Blood pressure, cholesterol, BMI, general health, and physical health indicators.
- **Lifestyle & Habits:** Smoking, physical activity, fruit and vegetable consumption, and alcohol consumption.
- **Medical History:** Stroke, heart disease, healthcare access, and related indicators.
- **Demographics:** Age group, sex, education, and income.

After entering the required information, users can click the prediction button to obtain the model's output and estimated prediction probability.

### 5. Model Persistence

The trained XGBoost model is saved using Python's Pickle module.

This allows the Streamlit application to load the previously trained model rather than training it again whenever the application is launched.

## Project Structure

```text
Diabetes-Mellitus-Prediction-Using-XGBoost/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

| File | Description |
|---|---|
| `app.py` | Streamlit application for user input and diabetes prediction. |
| `train_model.py` | Data preprocessing, XGBoost training, model evaluation, and model saving. |
| `requirements.txt` | Required Python libraries and dependencies. |
| `README.md` | Project documentation. |
| `.gitignore` | Specifies files and folders excluded from version control. |

## Installation and Execution

### Prerequisites

- Python 3.9 or later
- pip package manager
- Diabetes dataset CSV file (`trail1.csv`)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Diabetes-Mellitus-Prediction-Using-XGBoost.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Diabetes-Mellitus-Prediction-Using-XGBoost
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Add the Dataset

Place the `trail1.csv` dataset in the project directory.

### Step 5: Train the Model

```bash
python train_model.py
```

This trains the XGBoost classifier, evaluates its performance, and generates the saved model file `diabetes_model.pkl`.

### Step 6: Launch the Application

```bash
streamlit run app.py
```

The Streamlit application will open in your default web browser.

## Future Enhancements

- Improve classification performance, particularly for the minority diabetes class.
- Explore class imbalance handling techniques.
- Perform hyperparameter optimization.
- Incorporate additional model evaluation metrics.
- Improve the user interface and prediction experience.
- Explore explainable AI techniques to provide better insights into model predictions.

## Disclaimer

This project is developed for academic and educational purposes to demonstrate the application of machine learning in healthcare-related predictive analysis.

The predictions generated by this application are experimental model outputs and **must not be considered medical diagnoses or a substitute for professional medical advice**.

## Author

**Pritika Biswas**

B.Tech – Computer Science and Engineering (Data Science)
