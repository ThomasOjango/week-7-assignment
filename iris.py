# Task 1: Load and Explore the Dataset

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load dataset with error handling
try:
    iris = load_iris(as_frame=True)
    df = iris.frame  # converts to pandas DataFrame
    print("Dataset loaded successfully.\n")
except FileNotFoundError:
    print("Error: File not found.")
except Exception as e:
    print(f"An error occurred: {e}")

# Display first few rows
print("First 5 rows of dataset:")
print(df.head())

# Explore structure
print("\nDataset info:")
print(df.info())

print("\nMissing values per column:")
print(df.isnull().sum())

# Clean dataset (no missing values in Iris, but example included)
df = df.dropna()

# ------------------------------------------------------
# Task 2: Basic Data Analysis

# Basic statistics
print("\nStatistical Summary:")
print(df.describe())

# Group by species and compute mean of numerical columns
print("\nAverage values by species:")
grouped = df.groupby("target").mean()
print(grouped)

# Identify patterns
print("\nInteresting Finding: Setosa flowers generally have smaller petal length and width compared to Versicolor and Virginica.")

# ------------------------------------------------------
# Task 3: Data Visualization

# Use Seaborn style
sns.set(style="whitegrid")

# 1. Line chart (simulate trend using sepal length across samples)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart: Sepal Length over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(8,5))
sns.barplot(x="target", y="petal length (cm)", data=df, estimator="mean")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species (0=Setosa, 1=Versicolor, 2=Virginica)")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=20, color="skyblue", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (relationship between sepal length and petal length)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs. Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
