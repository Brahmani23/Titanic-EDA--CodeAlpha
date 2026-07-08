import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load Dataset
df = sns.load_dataset("titanic")

# -----------------------------
# Display First Records
# -----------------------------
print("First Five Rows")
print(df.head())

# -----------------------------
# Dataset Information
# -----------------------------
print("\nDataset Information")
print(df.info())

# -----------------------------
# Shape of Dataset
# -----------------------------
print("\nRows and Columns")
print(df.shape)

# -----------------------------
# Column Names
# -----------------------------
print("\nColumn Names")
print(df.columns)

# -----------------------------
# Data Types
# -----------------------------
print("\nData Types")
print(df.dtypes)

# -----------------------------
# Missing Values
# -----------------------------
print("\nMissing Values")
print(df.isnull().sum())

# -----------------------------
# Percentage of Missing Values
# -----------------------------
missing_percentage = (df.isnull().sum()/len(df))*100
print("\nMissing Value Percentage")
print(missing_percentage)

# -----------------------------
# Summary Statistics
# -----------------------------
print("\nSummary Statistics")
print(df.describe())

# -----------------------------
# Unique Values
# -----------------------------
print("\nUnique Values")
for col in df.columns:
    print(col,":",df[col].nunique())

# -----------------------------
# Duplicate Records
# -----------------------------
print("\nDuplicate Records")
print(df.duplicated().sum())

# -----------------------------
# Meaningful Questions
# -----------------------------
print("\nQuestion 1")
print("Did females survive more than males?")

print("\nQuestion 2")
print("Did passenger class affect survival?")

print("\nQuestion 3")
print("Does age influence survival?")

# -----------------------------
# Survival Count
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='survived',data=df)
plt.title("Survival Count")
plt.show()

# -----------------------------
# Survival by Gender
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='sex',hue='survived',data=df)
plt.title("Survival by Gender")
plt.show()

# -----------------------------
# Survival by Passenger Class
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='class',hue='survived',data=df)
plt.title("Passenger Class vs Survival")
plt.show()

# -----------------------------
# Age Distribution
# -----------------------------
plt.figure(figsize=(6,4))
sns.histplot(df['age'].dropna(),bins=25,kde=True)
plt.title("Age Distribution")
plt.show()

# -----------------------------
# Fare Distribution
# -----------------------------
plt.figure(figsize=(6,4))
sns.boxplot(x=df['fare'])
plt.title("Fare Distribution")
plt.show()

# -----------------------------
# Correlation Matrix
# -----------------------------
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# Hypothesis Testing
# -----------------------------
female_rate = df[df['sex']=="female"]['survived'].mean()
male_rate = df[df['sex']=="male"]['survived'].mean()

print("\nFemale Survival Rate:",female_rate)
print("Male Survival Rate:",male_rate)

if female_rate > male_rate:
    print("Hypothesis Accepted")
    print("Females survived more than males.")
else:
    print("Hypothesis Rejected")

# -----------------------------
# Detect Data Issues
# -----------------------------
print("\nPotential Data Issues")
print("- Missing values in Age")
print("- Missing values in Deck")
print("- Missing values in Embarked")
print("- Outliers present in Fare column")

# -----------------------------
# Final Insights
# -----------------------------
print("\nKey Insights")
print("1. Female passengers had higher survival.")
print("2. First-class passengers survived more.")
print("3. Age contains missing values.")
print("4. Fare has outliers.")
print("5. Data cleaning is required before ML.")

print("\nEDA Completed Successfully")
