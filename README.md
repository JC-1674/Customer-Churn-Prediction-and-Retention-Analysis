# Customer Churn Prediction and Retention Analysis

## Table of Contents

1. [Project Overview](#project-overview)
2. [Business Problem](#business-problem)
3. [Dataset](#dataset)
4. [Exploratory Data Analysis](#exploratory-data-analysis)
5. [Feature Engineering and Preprocessing](#feature-engineering-and-preprocessing)
6. [Model Development](#model-development)
7. [Model Evaluation](#model-evaluation)
8. [Model Interpretation](#model-interpretation)
9. [Interactive Application](#interactive-application)
10. [Application Screenshots](#application-screenshots)
11. [Testing](#testing)
12. [Installation and Usage](#installation-and-usage)
13. [Limitations and Future Improvements](#limitations-and-future-improvements)

## 1. Project Overview

This project explores customer churn prediction using machine learning, with the goal of identifying customers who may be at risk of leaving a telecommunications service provider.

Using the IBM Telco Customer Churn dataset, this project covers the full machine learning workflow, including exploratory data analysis, data preprocessing, feature engineering, model development, hyperparameter tuning, and model evaluation.

Multiple classification algorithms are evaluated and compared, with particular attention to identifying churners in an imbalanced dataset. Model interpretation techniques, including feature importance, permutation importance, and SHAP, are also used to better understand the factors influencing predictions.

The project also includes an interactive Streamlit application that allows users to enter customer information and receive an estimated churn probability from the trained Random Forest model.


## 2. Business Problem

Customer churn is an important concern for telecommunications companies because losing existing customers can negatively affect recurring revenue and increase the costs associated with acquiring new customers.

Identifying customers who are more likely to leave allows businesses to investigate potential issues and consider targeted retention strategies before those customers discontinue their services.

The objective of this project is to develop a classification model that estimates the likelihood of customer churn based on customer demographics, account information, subscribed services, and billing details.

Rather than focusing solely on overall prediction accuracy, the project places particular emphasis on identifying potential churners. Missing a customer who is likely to leave may represent a missed opportunity for retention, while incorrectly flagging a customer introduces the possibility of unnecessary retention efforts. Balancing these competing outcomes is therefore an important part of model evaluation.

## 3. Dataset

This project uses the **IBM Telco Customer Churn dataset**, which contains customer information from a telecommunications company.

**Dataset source:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)

### Dataset Overview

- **Number of observations:** 7,043 customers
- **Number of original features:** 20
- **Target variable:** `Churn`
- **Target classes:** `Yes` and `No`
- **Missing values:** 11 blank entries in `TotalCharges`, which were converted to missing numeric values during preprocessing.

The dataset contains several categories of customer information:

- **Demographics:** Gender, senior citizen status, partner status, and dependents.
- **Account information:** Tenure, contract type, payment method, and paperless billing.
- **Subscribed services:** Phone service, internet service, online security, online backup, device protection, technical support, and streaming services.
- **Billing information:** Monthly charges and total charges.

### Target Distribution

The target variable, `Churn`, indicates whether a customer discontinued their service.

- **No:** 5,174 customers (73.46%)
- **Yes:** 1,869 customers (26.54%)

This represents a moderately imbalanced classification problem, with customers who did not churn making up the majority of the dataset.

The dataset is a historical snapshot rather than a longitudinal record of customer behavior over time. Consequently, the model estimates churn likelihood based on the available customer information rather than predicting exactly when a customer will leave.

## 4. Exploratory Data Analysis

Exploratory data analysis was performed to examine customer characteristics, identify patterns associated with churn, and better understand the relationships between individual features and the target variable.

### Key Findings

**1. Customer Tenure**

Customers who churned generally had shorter tenures than customers who remained:

- Customers who did not churn had an average tenure of approximately 37.57 months.
- Customers who churned had an average tenure of approximately 17.98 months.
- The median tenure of churned customers was only 10 months, compared to 38 months for customers who remained.

This suggests that newer customers may represent an important group for retention efforts.

**2. Contract Type**

Contract type showed one of the strongest differences in churn rates:

| Contract Type | Churn Rate |
|---|---:|
| Month-to-month | 42.71% |
| One year | 11.27% |
| Two year | 2.83% |

Customers with month-to-month contracts had substantially higher churn rates than customers with longer-term contracts.

**3. Internet Service and Additional Services**

Internet service type also showed notable differences:

- Fiber optic customers had a churn rate of 41.89%.
- DSL customers had a churn rate of 18.96%.
- Customers without internet service had a churn rate of 7.40%.

Customers without online security and technical support also had relatively high churn rates, at approximately 41.77% and 41.64%, respectively.

**4. Payment Method**

Electronic check users had a churn rate of 45.29%, considerably higher than customers using automatic bank transfers (16.71%) or automatic credit card payments (15.24%).

**5. Monthly and Total Charges**

Customers who churned had higher average monthly charges:

- Customers who did not churn: approximately $61.27.
- Customers who churned: approximately $74.44.

However, customers who churned had lower average total charges, approximately $1,531.80 compared to $2,549.91 for customers who remained. This is consistent with their substantially shorter average tenure.

### Correlation Analysis

Several numerical features showed relationships with the churn target:

| Feature | Correlation with Churn |
|---|---:|
| Tenure | -0.352 |
| Monthly Charges | 0.193 |
| Total Charges | -0.198 |
| Senior Citizen | 0.151 |

Tenure had the strongest correlation among these numerical features, with longer-tenured customers generally being less likely to churn.

Total Charges was also strongly correlated with tenure (0.826), suggesting that these two features contain overlapping information.

### EDA Conclusions

Overall, the exploratory analysis identified several features worth investigating during model development:

- Contract type, particularly month-to-month contracts.
- Customer tenure.
- Internet service type, particularly fiber optic service.
- Payment method, particularly electronic check.
- Availability of additional services such as online security and technical support.
- Monthly and total charges.

These findings helped guide subsequent feature engineering and model interpretation.

It is important to note that these relationships are observational and do not establish that any particular customer characteristic directly causes churn.

## 5. Feature Engineering and Preprocessing

Before training the classification models, the dataset was cleaned and transformed into a format suitable for machine learning.

### Data Cleaning

- Removed `customerID` because it serves as a unique identifier rather than a meaningful predictive feature.
- Converted `TotalCharges` from an object column into a numeric column.
- Converted the 11 blank `TotalCharges` entries into missing values, allowing them to be handled by the preprocessing pipeline.
- Separated the target variable (`Churn`) from the input features.

### Feature Preparation

The input features were divided into two groups:

**Numerical Features**
- `tenure`
- `MonthlyCharges`
- `TotalCharges`

**Categorical Features**

The remaining 16 features, including `SeniorCitizen`, were treated as categorical variables.

### Preprocessing Pipelines

Scikit-learn pipelines and a `ColumnTransformer` were used to apply separate transformations to numerical and categorical features.

**Numerical Pipeline**
1. Missing values were handled using median imputation.
2. Features were standardized using `StandardScaler`.

**Categorical Pipeline**
1. Missing values were handled using most-frequent imputation.
2. Features were converted into numerical representations using `OneHotEncoder`, with `handle_unknown="ignore"` to accommodate previously unseen categories.

The preprocessing steps were integrated directly into each model's training pipeline. This ensured that transformations were fitted using training data rather than the entire dataset, helping prevent data leakage during cross-validation.

### Train/Test Split

The dataset was divided using a stratified train/test split:

- **Training set:** 5,634 observations (80%)
- **Testing set:** 1,409 observations (20%)
- **Random state:** 42

Stratification preserved approximately the same churn class distribution in both subsets.

The resulting preprocessing pipeline generated 46 transformed features when fitted on the training dataset.

## 6. Model Development

Four classification algorithms were initially evaluated to establish a performance baseline and compare different approaches to predicting customer churn.

### Initial Models

The following algorithms were trained using the same preprocessing pipeline:

1. **Logistic Regression** — A linear classification model used as an interpretable baseline.
2. **Decision Tree** — A tree-based model capable of capturing nonlinear relationships and feature interactions.
3. **Random Forest** — An ensemble of decision trees designed to improve predictive performance and reduce overfitting compared to an individual decision tree.
4. **Gradient Boosting** — An ensemble method that builds trees sequentially, with each new tree attempting to improve on previous predictions.

### Cross-Validation

Model performance was initially evaluated using stratified 5-fold cross-validation.

The primary optimization metric was the F1-score for the positive class (`Churn = Yes`), balancing precision and recall.

Accuracy, precision, recall, and F1-score were also tracked to provide a broader comparison of model performance.

### Hyperparameter Tuning

After the initial comparison, Logistic Regression, Random Forest, and Gradient Boosting were selected for further tuning.

Grid search with 5-fold stratified cross-validation was used to explore different hyperparameter combinations.

The tuning process focused on parameters such as:

- **Logistic Regression:** Regularization strength (`C`) and class weighting.
- **Random Forest:** Number of trees, maximum tree depth, minimum samples required for a split, and class weighting.
- **Gradient Boosting:** Number of estimators, learning rate, maximum tree depth, and minimum samples required for a split.

Class weighting was explored to address the imbalance between churners and non-churners.

The Decision Tree was not included in the final model comparison because its initial cross-validation performance was weaker than the other candidates.

## 7. Model Evaluation

The three tuned models were evaluated on the held-out test set using accuracy, precision, recall, F1-score, and ROC-AUC.

### Test Set Performance

The initial comparison used the default classification threshold of 0.50.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7417 | 0.5087 | **0.7861** | 0.6176 | 0.8407 |
| Random Forest | 0.7686 | 0.5472 | 0.7433 | **0.6304** | 0.8421 |
| Gradient Boosting | **0.8070** | **0.6700** | 0.5374 | 0.5964 | **0.8445** |

### Model Comparison

Each model demonstrated different strengths:

- **Logistic Regression** achieved the highest recall, identifying the largest proportion of actual churners. However, its lower precision resulted in more false-positive predictions.
- **Random Forest** achieved the highest F1-score, providing the strongest balance between precision and recall among the three models.
- **Gradient Boosting** achieved the highest accuracy, precision, and ROC-AUC, but had considerably lower recall, meaning it missed more actual churners.

No single model was best across every metric. The preferred model therefore depends on the relative importance of identifying potential churners versus avoiding unnecessary retention efforts.

### Classification Threshold Optimization

Because identifying potential churners was a primary objective, additional experimentation was conducted to determine whether adjusting the classification threshold could improve recall.

The Random Forest model was selected for this experiment because it achieved the highest F1-score among the tuned models.

Out-of-fold predictions generated through cross-validation were used to evaluate thresholds between 0.20 and 0.70.

A threshold of **0.45** was selected as the operating threshold. Although the highest cross-validation F1-score occurred at 0.50, the difference was very small. A threshold of 0.45 provided slightly higher recall with a negligible reduction in F1-score.

### Random Forest: Threshold Comparison

| Metric | Threshold 0.50 | Threshold 0.45 |
|---|---:|---:|
| Accuracy | 0.7686 | 0.7544 |
| Precision | 0.5472 | 0.5251 |
| Recall | 0.7433 | **0.7834** |
| F1-score | **0.6304** | 0.6288 |
| ROC-AUC | 0.8421 | 0.8421 |

Lowering the threshold to 0.45 increased recall by approximately 4 percentage points, while reducing precision by approximately 2.2 percentage points.

The F1-score decreased by only 0.0016, indicating a relatively small tradeoff in overall precision-recall balance.

### Final Model Selection

The tuned Random Forest model with a classification threshold of 0.45 was selected for the interactive application.

This configuration prioritizes identifying a larger proportion of potential churners while maintaining a similar F1-score to the default threshold.

The threshold was selected using cross-validation predictions from the training data, while the held-out test set was used to evaluate the resulting model configuration.

These results suggest that the Random Forest model offers a reasonable balance for the project's retention-focused objective. However, the appropriate operating threshold would ultimately depend on the costs and benefits of different retention strategies.

## 8. Model Interpretation

To better understand the factors influencing the Random Forest model's predictions, three model interpretation techniques were explored: built-in feature importance, permutation importance, and SHAP.

### 1. Built-in Feature Importance

Random Forest's built-in feature importance was used to examine which transformed features contributed most to the model's decisions.

After grouping one-hot encoded features by their original variables, the most influential features included:

| Feature | Relative Importance |
|---|---:|
| Contract | 0.2190 |
| Tenure | 0.1250 |
| TotalCharges | 0.0980 |
| OnlineSecurity | 0.0791 |
| MonthlyCharges | 0.0743 |
| InternetService | 0.0674 |
| TechSupport | 0.0608 |
| PaymentMethod | 0.0603 |

Contract type was the most influential feature, accounting for approximately 21.9% of the summed impurity-based importance.

This was consistent with the exploratory analysis, which showed substantially higher churn rates among customers with month-to-month contracts.

### 2. Permutation Importance

Permutation importance was used as a complementary technique to evaluate how much model performance changed when individual input features were randomly shuffled.

Unlike built-in feature importance, this approach evaluates the effect of disrupting each feature on the model's predictive performance.

Using F1-score at the selected 0.45 threshold, the most influential features included:

| Feature | Mean F1-score Decrease |
|---|---:|
| Contract | 0.1032 |
| InternetService | 0.0327 |
| Tenure | 0.0264 |
| TotalCharges | 0.0212 |

Contract again emerged as the most influential feature.

Some features that ranked relatively highly in the built-in importance analysis had much smaller permutation importance values. This may indicate overlapping predictive information between features, as well as differences between the two importance methods.

### 3. SHAP Analysis

SHAP (SHapley Additive exPlanations) was used to examine how individual features contributed to model predictions.

A sample of 300 test observations was used for the analysis.

The global SHAP analysis highlighted several influential features:

- **Contract:** Month-to-month contracts generally pushed predictions toward churn, while longer-term contracts tended to push predictions away from churn.
- **Tenure:** Lower tenure generally contributed toward higher churn predictions, while higher tenure tended to contribute toward lower predictions.
- **InternetService:** Fiber optic service was associated with stronger churn predictions.
- **TotalCharges:** Lower total charges often contributed toward higher churn predictions, reflecting their relationship with customer tenure.
- **MonthlyCharges:** Contributions varied depending on the customer and other feature values.

SHAP also provided insight into individual predictions through waterfall plots.

For example, the analysis examined both a correctly identified churner and a false-positive prediction. The false-positive customer had several characteristics associated with higher churn predictions, including shorter tenure, fiber optic internet service, higher monthly charges, and a month-to-month contract.

Although the model predicted a high churn probability for this customer, the actual outcome was that the customer did not churn.

### Interpretation Summary

Across the three techniques, contract type and tenure consistently emerged as important features.

The analysis also demonstrated how different features can interact when producing individual predictions. A customer's estimated churn probability is influenced by a combination of characteristics rather than any single factor.

These interpretation methods describe how the trained model

## 9. Interactive Application

A Streamlit application was developed to make the trained Random Forest model accessible through an interactive interface.

## Project Structure
Customer-Churn-Prediction-and-Retention-Analysis/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_feature_engineering.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train.py
│   └── prediction.py
├── models/
│   └── random_forest_churn.joblib
├── reports/
│   └── figures/
├── app/
│   └── app.py
├── tests/
│   ├── test_prediction.py
│   ├── test_preprocessing.py
│   └── test_train.py
├── requirements.txt
└── README.md

## 10. Application Screenshots

### Customer Input Form

The application allows users to enter customer demographics, subscribed services, and account information.

![Customer Input Form](screenshots/customer_input.png)

### Churn Prediction Results

After submitting the form, users receive an estimated churn probability and a predicted classification based on the selected threshold.

![Churn Prediction Results](screenshots/prediction_results.png)

### Application Features

Users can enter information for an individual customer across three sections:

- **Customer Profile:** Demographic information, relationship status, dependents, and tenure.
- **Services:** Phone service, internet service, online security, technical support, and other subscribed services.
- **Account and Billing:** Contract type, payment method, paperless billing, monthly charges, and total charges.

After submitting the form, the application displays:

- The customer's estimated churn probability.
- The predicted churn classification (`Yes` or `No`).
- A visual probability indicator.
- An explanation of the classification threshold.

The application uses the saved Random Forest model and its selected classification threshold of 0.45. Predictions are generated using the same preprocessing pipeline applied during model training.

### Running the Application

From the project root directory, activate the project's virtual environment and run:

```bash
streamlit run app/app.py
```

Streamlit will launch the application in a local browser window, allowing users to enter customer information and explore individual predictions.

The application is intended as a demonstration of the trained model rather than a production-ready customer retention system.

## 11. Testing

Automated tests were added using `pytest` to verify important parts of the project's preprocessing, training, and prediction functionality.

### Test Coverage

The test suite covers three main areas:

**1. Preprocessing Tests**
- Verify that `TotalCharges` is correctly converted into a numeric column.
- Confirm that the preprocessing pipeline can transform customer data successfully.
- Check that the transformed feature dimensions match the generated feature names.

**2. Model Training Tests**
- Verify that the dataset loads and is cleaned correctly.
- Confirm that the training and testing split preserves the target class distribution.
- Check that the expected model pipelines are created with the appropriate preprocessing and classifier steps.

**3. Prediction Tests**
- Verify that customers are classified as potential churners when their predicted probability exceeds the selected threshold.
- Confirm that customers below the threshold are classified as non-churners.
- Check that a probability exactly equal to the threshold is classified as churn, consistent with the prediction logic.

### Running the Tests

From the project root directory, activate the project's virtual environment and run:

```bash
python -m pytest -v
```

### Test Results

The complete test suite currently contains **8 automated tests**, all of which pass successfully.

These tests help verify that the core preprocessing, training setup, and prediction functionality behave as expected. They do not guarantee model accuracy or replace evaluation on unseen data.

## 12. Installation and Usage

### Prerequisites

- Python 3.11
- Git
- A code editor such as Visual Studio Code

### 1. Clone the Repository

git clone https://github.com/JC-1674/Customer-Churn-Prediction-and-Retention-Analysis.git
cd Customer-Churn-Prediction-and-Retention-Analysis

### 2. Create a Virtual Environment

Create a virtual environment using Python:

python -m venv .venv

Activate it:

Windows (PowerShell):

.venv\Scripts\Activate.ps1

macOS / Linux:

source .venv/bin/activate

### 3. Install Dependencies

Install the required packages from requirements.txt:

python -m pip install -r requirements.txt

### 4. Explore the Notebooks

The project includes two Jupyter notebooks:

- 01_data_exploration.ipynb — Exploratory analysis of customer characteristics and churn patterns.

- 02_feature_engineering.ipynb — Feature preparation, model development, evaluation, threshold optimization, and model interpretation.

Open the project in Visual Studio Code and run the notebooks using the project's virtual environment as the selected Python kernel.

### 5. Run the Streamlit Application

From the project root directory, run:

streamlit run app/app.py

The application will open in your browser, where you can enter customer information and generate a churn prediction.

### 6. Run Automated Tests

To execute the project's automated test suite:

python -m pytest -v

The tests cover preprocessing, model training setup, and prediction behavior.

## 13. Limitations and Future Improvements

### Limitations

Although the models demonstrated useful predictive performance, several limitations should be considered:

- **Historical Dataset:** The IBM Telco Customer Churn dataset represents a historical snapshot of customer information. It does not capture how customer behavior changes over time or provide a complete picture of the events leading to churn.
- **Generalizability:** Model performance was evaluated using a held-out subset of the same dataset. Its performance on customers from other telecommunications providers or different time periods has not been established.
- **Prediction Errors:** The selected threshold prioritizes recall, which means some customers who would not actually churn are still classified as potential churn risks. In a real business setting, the costs of false positives and false negatives would need to be considered.
- **Interpretability:** Feature importance, permutation importance, and SHAP explain how the trained model uses available information. They do not establish causal relationships between customer characteristics and churn.
- **Limited Business Context:** The dataset does not include information about retention campaign costs, customer lifetime value, or whether a particular intervention successfully prevents churn.

### Future Improvements

Several extensions could make this project more useful and robust:

1. **Cost-Sensitive Threshold Optimization:** Incorporate the financial costs of missed churners and unnecessary retention efforts when selecting a classification threshold.
2. **External Model Validation:** Evaluate the trained model on additional datasets or customer populations to better understand its generalizability.
3. **Model Monitoring:** Introduce monitoring for changes in customer characteristics, prediction distributions, and model performance over time.
4. **Retention Strategy Analysis:** Extend the project beyond churn prediction by investigating which retention strategies may be most effective for different customer segments.
5. **Advanced Modeling:** Explore additional algorithms, feature engineering approaches, or ensemble methods to determine whether predictive performance can be improved.

These improvements would help move the project beyond predicting churn likelihood toward supporting more informed customer retention decisions.