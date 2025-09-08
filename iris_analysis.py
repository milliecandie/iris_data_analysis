# Assignment: Data Analysis and Visualization with Pandas & Matplotlib
# Student Work - Millicent Makokha

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------
# Task 1: Data Loading & Exploration
# ---------------------------
# Load iris dataset directly from seaborn (no download needed)
df = sns.load_dataset("iris")

print("=== First 5 rows of the dataset ===")
print(df.head())

print("\n=== Dataset Info ===")
print(df.info())

print("\n=== Summary Statistics ===")
print(df.describe() )

# ---------------------------
# Task 2: Basic Data Analysis
# ---------------------------
# Grouping example: Average sepal length by species
grouped = df.groupby("species")["sepal_length"].mean()
print("\n=== Average Sepal Length by Species ===")
print(grouped)

# ---------------------------
# Task 3: Data Visualization
# ---------------------------

# 1. Line Chart - Sepal Length Trend
plt.figure()
plt.plot(df.index, df["sepal_length"], label="Sepal Length", color="red", linestyle="--")
plt.title("Sepal Length Trend Across Dataset")
plt.xlabel("Record Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.savefig("/storage/emulated/0/Download/line_chart.png")  # saved in Downloads
plt.show()

# 2. Bar Chart - Average Sepal Length by Species
plt.figure()
df.groupby("species")["sepal_length"].mean().plot(kind="bar", color=["cyan", "magenta", "yellow"])
plt.title("Average Sepal Length for Each Species")
plt.xlabel("Species")
plt.ylabel("Average Sepal Length (cm)")
plt.savefig("/storage/emulated/0/Download/bar_chart.png")
plt.show()

# 3. Histogram - Distribution of Petal Length
plt.figure()
df["petal_length"].hist(bins=20, color="teal", edgecolor="black")
plt.title("Distribution of Petal Length in Iris Dataset")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Number of Flowers")
plt.savefig("/storage/emulated/0/Download/histogram.png")
plt.show()

# 4. Scatter Plot - Sepal vs Petal Length
plt.figure()
plt.scatter(df["sepal_length"], df["petal_length"], color="darkorange", alpha=0.6, marker="x")
plt.title("Relationship Between Sepal and Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.savefig("/storage/emulated/0/Download/scatter_plot.png")
plt.show()

# ---------------------------
# Task 4: Findings / Observations
# ---------------------------
print("\n=== Findings / Observations ===")
print("1. Sepal length changes across samples but is consistent within each species.")
print("2. Iris Virginica has the longest average sepal length among the species.")
print("3. Petal length distribution shows most values fall within certain ranges.")
print("4. There is a positive relationship: longer sepals usually mean longer petals.")