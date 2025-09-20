
# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

sns.set(style="whitegrid")

#Loading data from Iris
try:
    iris_data = load_iris(as_frame=True)
    df = iris_data.frame
    

    print(" Dataset loaded successfully!\n")

except FileNotFoundError:
    print(" Error: File not found. Please check your dataset path.")
except Exception as e:
    print(" An error occurred while loading the dataset:", e)

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Dataset structure
print("\nDataset info:")
print(df.info())

# Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

#handling null values
df = df.dropna() 

# DATA ANALYSIS

# Descriptive statistics
print("\nBasic statistics:")
print(df.describe())

# Grouping
grouped = df.groupby("target").mean()
print("\nMean values grouped by species:")
print(grouped)

# Interesting finding example:
print("\nObservation: The average petal length increases as we move from Setosa to Virginica.")

#DATA VISUALISATION

# Line Chart 
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart of Sepal Length over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

#  2. Bar Chart 
plt.figure(figsize=(8, 5))
species_names = iris_data.target_names
avg_petal = df.groupby("target")["petal length (cm)"].mean()
plt.bar(species_names, avg_petal)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram 
plt.figure(figsize=(8, 5))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

#  4. Scatter Plot 
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", data=df, palette="Set2")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species", labels=species_names)
plt.show()

#OUTPUTS
print("\nFindings:")
print("1. Sepal length generally increases with index in this dataset.")
print("2. Setosa species has the smallest petal length on average.")
print("3. Sepal width is roughly normally distributed around 3 cm.")
print("4. Scatter plot shows clear separation between Setosa and other species.")
