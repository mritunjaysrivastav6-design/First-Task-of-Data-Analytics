# # Student Performance Analysis Project
# This notebook follows the standard data science workflow to analyze the factors affecting student performance using the `student-mat.csv` dataset.

# ### Steps Covered:
# 1. **Load Dataset** using Pandas
# 2. **Explore & Clean Data** to check for missing values, duplicates, and data types
# 3. **Analyze Data** to answer specific academic performance questions
# 4. **Visualize Data** using Matplotlib and Seaborn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD DATASET
# Note: The student-mat.csv dataset from UCI typically uses a semicolon ';' as a separator.
# If your downloaded file uses standard commas, you can remove the sep=';' parameter.
try:
    df = pd.read_csv(r"C:\Users\mritu\Downloads\student\student-mat.csv", sep=';')
except FileNotFoundError:
    print("Error: 'student-mat.csv' not found. Please ensure the file is in your working directory.")

# 2. EXPLORE & CLEAN DATA

print("=== 1. Dataset Shape ===")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

print("=== 2. Missing Values Per Column ===")
# Checking for missing values
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "No missing values found.")
print("\n")

print("=== 3. Removing Duplicates ===")
initial_rows = df.shape[0]
df = df.drop_duplicates()
print(f"Removed {initial_rows - df.shape[0]} duplicate rows.\n")

print("=== 4. Dataset Data Types (First 10 columns) ===")
print(df.dtypes.head(10))

# ## Step 3: Analysis Questions
# Now we will write Python code to answer the following specific questions:
# 1. What is the average final grade (`G3`)?
# 2. How many students scored above 15 in their final grade?
# 3. Is study time (`studytime`) correlated with final performance?
# 4. Which gender (`sex`) performs better on average?

# 3. ANALYSIS QUESTIONS

# Q1: Average final grade (G3)
avg_g3 = df['G3'].mean()
print(f"1. Average Final Grade (G3): {avg_g3:.2f} / 20")

# Q2: How many students scored above 15?
high_achievers = df[df['G3'] > 15].shape[0]
print(f"2. Number of students who scored above 15: {high_achievers}")

# Q3: Is study time correlated with performance?
# Correlation ranges from -1 to 1. Closer to 1 means strong positive relationship.
correlation = df['studytime'].corr(df['G3'])
print(f"3. Correlation between Study Time and Final Grade: {correlation:.3f}")

# Q4: Which gender performs better on average?
gender_perf = df.groupby('sex')['G3'].mean()
print("\n4. Average score by Gender:")
print(gender_perf)

# ## Step 4: Visualizations
# To make these findings easily digestible, we will generate three distinct plots:
# 1. A **Histogram** to see the overall distribution of final grades (`G3`).
# 2. A **Scatterplot** (with slight jitter) to observe how study time trends with final scores.
# 3. A **Bar Chart** comparing the average performance of male (`M`) vs female (`F`) students.

# 4. VISUALIZATIONS
sns.set_theme(style="whitegrid")

# Create a figure canvas large enough for all three plots side-by-side
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

# Plot 1: Histogram of grades
sns.histplot(df['G3'], bins=15, kde=True, ax=axes[0], color='royalblue')
axes[0].set_title('Distribution of Final Grades (G3)')
axes[0].set_xlabel('Final Grade (0-20)')
axes[0].set_ylabel('Count of Students')

# Plot 2: Scatterplot (Study Time vs Grades)
# Note: Since studytime is an integer (1 to 4), we add x_jitter to see overlapping points clearly
sns.stripplot(x='studytime', y='G3', data=df, ax=axes[1], color='darkorange', alpha=0.6)
axes[1].set_title('Study Time vs. Final Grade')
axes[1].set_xlabel('Weekly Study Time Category (1 to 4)')
axes[1].set_ylabel('Final Grade (G3)')
axes[1].set_xticks([1, 2, 3, 4])

# Plot 3: Bar chart (Male vs Female average score)
sns.barplot(x='sex', y='G3', data=df, ax=axes[2], palette='muted', errorbar=None)
axes[2].set_title('Average Score by Gender')
axes[2].set_xlabel('Gender (F: Female, M: Male)')
axes[2].set_ylabel('Average Final Grade')

# Adjust layout and display plots
plt.tight_layout()
plt.show()