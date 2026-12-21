🌿 GreenLedger AI – Loan Intelligence & Risk Assessment Platform

GreenLedger AI is a machine-learning-powered loan intelligence platform designed to support financial institutions and lending businesses in evaluating loan applicants and understanding repayment likelihood.

The platform uses Logistic Regression to analyse applicant financial and employment information, estimate the probability of loan repayment, and generate data-driven assessment insights through an interactive dashboard.

🚀 Project Overview

GreenLedger AI explores how machine learning can support smarter lending decisions by identifying patterns in historical loan repayment data.

Users can enter an applicant's financial and employment details to receive a predicted repayment probability, a classification based on a configurable decision threshold, and an automated assessment summary.

✨ Key Features

- Intelligent Loan Assessment: Estimates the likelihood of an applicant repaying a loan.
- Repayment Probability Prediction: Provides probability scores to support risk evaluation.
- Interactive Decision Threshold: Allows users to adjust the classification threshold.
- Automated Assessment Insights: Generates readable summaries from model predictions and applicant information.
- Model Explainability: Visualises model coefficients to help users understand feature relationships.
- Data Visualisation: Presents model insights through interactive charts and graphical elements.
- Preprocessing Pipeline: Integrates StandardScaler and Logistic Regression into a single machine-learning pipeline.
- Interactive Dashboard: Provides a responsive and user-friendly experience.

🧠 Machine Learning Model

The project uses Logistic Regression, a supervised machine learning algorithm for binary classification.

The model predicts two possible outcomes:

- "1" – Repaid
- "0" – Not Repaid

Input Features

Feature| Description
Monthly Income| Applicant's monthly income
Loan Amount| Requested loan amount
Years Employed| Employment duration
Previous Defaults| Number of previous loan defaults

Machine Learning Workflow

1. Data generation and inspection.
2. Exploratory data analysis.
3. Data preprocessing.
4. Feature scaling using StandardScaler.
5. Training and testing data separation.
6. Logistic Regression model training.
7. Model evaluation using classification metrics.
8. Confusion matrix analysis.
9. Decision Tree comparison.
10. Decision threshold experimentation.
11. Model serialization and saving.
12. Integration into the Streamlit application.

🛠️ Technology Stack

- Python – Core programming language.
- Pandas – Data manipulation and analysis.
- NumPy – Numerical computing.
- Scikit-learn – Machine learning and preprocessing.
- Matplotlib – Data visualisation.
- Plotly – Interactive charts and visual analytics.
- Joblib – Model serialization and loading.
- Streamlit – Interactive web application framework.

📊 Model Evaluation

The project explores model performance using:

- Accuracy
- Precision
- Recall
- Classification Report
- Confusion Matrix
- Decision Threshold Analysis

It also compares Logistic Regression with a Decision Tree classifier to examine their classification performance.

🎨 User Interface

GreenLedger AI features a modern financial technology-inspired interface, combining forest green, white and complementary colours.

The dashboard is designed around accessibility, interactive controls, visual analytics and clear presentation of applicant assessment results.

🎯 Project Objective

The primary objective is to demonstrate how machine learning, data preprocessing and interactive application development can be combined to create an intelligent loan repayment assessment tool.

GreenLedger AI is designed as a decision-support prototype. Its current model uses synthetic demonstration data and requires validation with representative, authorised financial data before any real-world lending application.

---

GreenLedger AI – Transforming Loan Data into Intelligent Risk Insights.
