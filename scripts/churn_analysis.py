import pandas as pd
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

print("\n" + "="*60)
print("CUSTOMER CHURN ANALYSIS & PREDICTION")
print("="*60)


# LOAD DATA

df = pd.read_csv("data/churn.csv")
print("\nData Preview:")
print(df.head())


# DATA CLEANING
# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Drop missing values
df = df.dropna()
print("\nData cleaned. Shape:", df.shape)

# EDA

print("\nChurn Distribution:")
print(df['Churn'].value_counts())
churn_rate = df['Churn'].value_counts(normalize=True)
print("\nChurn Rate:")
print(churn_rate)
print("\nChurn by Contract:")
print(df.groupby('Contract')['Churn'].value_counts())


# VISUALIZATION

# Churn distribution plot
plt.figure(figsize=(5,4))
df['Churn'].value_counts().plot(kind='bar', color=['blue','orange'])
plt.title("Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Count")
plt.show()
plt.savefig("dashboard/churn_distribution.png", bbox_inches='tight')
plt.close()

# FEATURE ENGINEERING

# Convert target variable
df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})
# Convert categorical variables
df = pd.get_dummies(df, drop_first=True)


# MODEL BUILDING

# Define features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model with class balancing
model = LogisticRegression(max_iter=2000, class_weight='balanced')
model.fit(X_train, y_train)
print("\nModel trained successfully!")


# EVALUATION

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\n" + "="*50)
print("MODEL PERFORMANCE SUMMARY")
print("="*50)
print(f"\nAccuracy: {accuracy:.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
plt.savefig("dashboard/confusion_matrix.png", bbox_inches='tight')
plt.close()
print("\nKey Observations:")
print("- Model performs well for non-churn customers")
print("- Recall for churn customers is lower → improvement needed")


# BUSINESS INSIGHTS

print("\nBUSINESS INSIGHTS:")
print("- Month-to-month contracts have highest churn")
print("- Long-term contracts reduce churn significantly")
print("- Churn rate is approximately 26%")
print("- Customer tenure and pricing impact churn")


# SAVE MODEL

os.makedirs("model", exist_ok=True)
with open("model/churn_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("\nModel and scaler saved successfully!")


# SAVE OUTPUT DATA

os.makedirs("output", exist_ok=True)
df.to_csv("output/processed_data.csv", index=False)

print("\nProcessed data saved!")

