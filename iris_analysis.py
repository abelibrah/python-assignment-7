# ========================================================
# Assignment: Analyzing Data with Pandas and Matplotlib
# ========================================================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ========================================================
# Task 1: Load and Explore the Dataset
# ========================================================

# Load Iris dataset
iris = load_iris(as_frame=True)

# Create DataFrame
df = iris.frame

# Display first 5 rows
print("First five rows of the dataset:")
print(df.head())

# Check dataset info
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# ========================================================
# Task 2: Basic Data Analysis
# ========================================================

# Basic statistics
print("\nBasic Statistics:")
print(df.describe())

# Group by species (target column)
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
grouped_species = df.groupby("species").mean()

print("\nMean values grouped by species:")
print(grouped_species)

# ========================================================
# Task 3: Data Visualization
# ========================================================

# 1. Line Chart
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.plot(df.index, df["petal length (cm)"], label="Petal Length")
plt.title("Line Chart: Sepal vs Petal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length per species)
plt.figure(figsize=(6,4))
sns.barplot(x="species", y="petal length (cm)", data=df, estimator="mean")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram of Sepal Length
plt.figure(figsize=(6,4))
plt.hist(df["sepal length (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: Sepal Length vs Petal Length
plt.figure(figsize=(6,4))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# ========================================================
# Final Observations
# ========================================================
print("\n--- Findings ---")
print("1. Setosa flowers are generally smaller with shorter petals.")
print("2. Virginica flowers are the largest, especially in petal length.")
print("3. Clear positive correlation between sepal length and petal length.")
print("4. Dataset is clean and balanced for analysis.")
