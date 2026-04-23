# Customer Churn Analysis & Prediction

## Project Overview

This project focuses on analyzing customer data and building a machine learning model to predict customer churn.
The goal is to identify customers who are likely to leave and understand key factors influencing churn.

## Tools & Technologies Used

* Python
* Pandas & NumPy
* Scikit-learn
* Matplotlib & Seaborn
* VS Code


## Project Structure

```
Customer_Churn_Project/
│
├── data/
│   └── churn.csv
├── scripts/
│   └── churn_pipeline.py
├── model/
│   ├── churn_model.pkl
│   └── scaler.pkl
├── output/
│   └── processed_data.csv
├── dashboard/
│   ├── churn_distribution.png
│   └── confusion_matrix.png
├── README.md
```

## Key Features

* Data cleaning and preprocessing
* Exploratory Data Analysis (EDA)
* Feature engineering (encoding categorical variables)
* Logistic Regression model with class balancing
* Model evaluation using accuracy and classification report
* Confusion matrix visualization
* Automatic saving of model and charts

## Model Performance

* **Accuracy:** ~78%
* **Precision (Churn):** ~70%
* **Recall (Churn):** ~30%

## Observations

* Model performs well for non-churn customers
* Recall for churn customers is lower
* Class imbalance affects prediction performance

## Business Insights

* Customers with **month-to-month contracts** have the highest churn
* **Long-term contracts** significantly reduce churn
* Customers with **higher monthly charges** are more likely to churn
* Overall churn rate is approximately **26%**

## Visualizations

### 🔹 Churn Distribution

![Churn Distribution](dashboard/churn_distribution.png)

### 🔹 Confusion Matrix

![Confusion Matrix](dashboard/confusion_matrix.png)


## How to Run the Project

1. Clone the repository:

```
git clone https://github.com/yourusername/customer-churn-project.git
```

2. Navigate to project folder:

```
cd Customer_Churn_Project
```

3. Install dependencies:

```
pip install pandas numpy matplotlib seaborn scikit-learn
```

4. Run the script:

```
python scripts/churn_pipeline.py
```



## Future Improvements

* Improve recall using advanced models (Random Forest, XGBoost)
* Perform hyperparameter tuning
* Build an interactive dashboard (Power BI / Streamlit)
* Deploy as a web application


## Contact

For any queries or suggestions, feel free to connect.
