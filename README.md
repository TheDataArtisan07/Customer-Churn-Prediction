# 📊 Customer Churn Prediction

## Overview

This project focuses on predicting customer churn using Machine Learning classification algorithms. The objective is to identify customers who are likely to leave a service based on their demographic, financial, and account-related information.

The project was developed as part of the **MLP May 2026 Kaggle Assignment – 2**.

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Category Encoders

## 📊 Project Workflow

### 1. Data Loading
- Loaded training, testing, and sample submission datasets.
- Examined dataset dimensions, column information, and data types.
- Generated descriptive statistics for numerical features.

### 2. Data Preprocessing

**Missing Value Handling:**
- Numerical features (`credit_score`, `acc_balance`, `prod_count`): Mean imputation.
- Categorical feature (`country`): Replaced missing values with `"Unknown"`.

**Duplicate Handling:**
- Removed the unnecessary `id` column.
- Identified and removed duplicate records.

**Outlier Detection and Treatment:**
- Used box plots to visualize outliers.
- Applied the Interquartile Range (IQR) method.
- Performed outlier capping on:
  - Credit Score
  - Age
  - Product Count

### 3. Exploratory Data Analysis (EDA)

Performed visual analysis to understand customer characteristics and their relationship with churn.

- Analyzed target class distribution to identify class imbalance.
- Used histograms to understand numerical feature distributions.
- Used count plots to examine categorical features.
- Used box plots to study numerical features against the target variable.
- Used cross-tabulation and bar plots to examine categorical features against customer churn.
- Investigated churn patterns associated with frequently occurring last names.

### 4. Feature Engineering and Transformation

Applied feature engineering techniques to improve the predictive information available to the models.

- **Customer Frequency:** Created `customer_freq` using the frequency of customer IDs.
- **Last Name Encoding:** Applied Target Encoding with smoothing = 10 to transform last names based on the target variable.
- Dropped the original customer ID and last name columns after feature extraction.

**Feature Scaling and Encoding:**

- Applied `StandardScaler` to numerical features:
  - Credit Score
  - Age
  - Tenure
  - Account Balance
  - Product Count
  - Estimated Salary
  - Customer Frequency

- Applied `OneHotEncoder` to categorical features:
  - Country
  - Gender

- Preserved remaining binary features such as `has_card` and `is_active`.

### 5. Model Building

Implemented and compared the following classification algorithms:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. AdaBoost Classifier
5. Gradient Boosting Classifier
6. Multi-Layer Perceptron (MLP) Classifier
7. XGBoost Classifier

The dataset was split into training and validation sets using an 80:20 ratio with stratification to preserve the target class distribution.

### 6. Model Evaluation

Used the **F1 Score** as the primary evaluation metric to compare model performance.

Models were ranked based on their validation F1 scores.

### 7. Hyperparameter Tuning

Applied `RandomizedSearchCV` to optimize three promising models.

**Gradient Boosting:**
- Number of estimators
- Learning rate
- Maximum depth
- Subsample
- Minimum samples split

**MLP Classifier:**
- Hidden layer sizes
- Activation function
- Regularization parameter (alpha)
- Learning rate
- Batch size

**XGBoost:**
- Number of estimators
- Maximum depth
- Learning rate
- Subsample
- Column sampling
- Gamma

Cross-validation was used during hyperparameter optimization.

### 8. Probability Blending and Threshold Optimization

Combined the predictions of the tuned Gradient Boosting and XGBoost models using weighted probability blending.

The ensemble used the following weights:

- Gradient Boosting: 70%
- XGBoost: 30%

Searched across different classification thresholds to identify the threshold that maximized the validation F1 score.

### 9. Final Prediction and Submission

- Retrained the tuned Gradient Boosting and XGBoost models using the complete training dataset.
- Processed the test dataset using the fitted preprocessing transformations.
- Generated prediction probabilities from both models.
- Combined the probabilities using the 70:30 weighted average.
- Applied the optimized classification threshold.
- Exported the final predictions into `submission.csv`.

## 🎯 Key Learnings

- Handling missing values and duplicate records.
- Detecting and treating outliers using the IQR method.
- Performing exploratory data analysis.
- Engineering meaningful features from customer information.
- Applying target encoding and one-hot encoding.
- Implementing multiple classification algorithms.
- Performing hyperparameter optimization using RandomizedSearchCV.
- Combining model predictions through weighted probability blending.
- Optimizing classification thresholds using the F1 score.
