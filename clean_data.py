import pandas as pd

# Step 1: Reading and Exploring CSV File

df = pd.read_csv("data/dirty_sales.csv")
print(df.head())
print(df.tail())
print(df.info())
print(df.shape)
print(df.columns)
print(df.describe())
print(df.sample(5))
print(df.dtypes)
print(df["Item"].unique())
print(df["Payment Method"].value_counts())


# Step 2: Handling Missing Values in CSV File

print("Missing values in each column:")
print(df.isnull().sum())

# convert numeric columns
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price Per Unit"] = pd.to_numeric(df["Price Per Unit"], errors="coerce")
df["Total Spent"] = pd.to_numeric(df["Total Spent"], errors="coerce")

# fill numeric missing values
df["Quantity"] = df["Quantity"].fillna(df["Quantity"].median())
df["Price Per Unit"] = df["Price Per Unit"].fillna(df["Price Per Unit"].median())

# fill categorical missing values
df["Payment Method"] = df["Payment Method"].fillna("Unknown")
df["Location"] = df["Location"].fillna("Unknown")

# drop rows where item is missing
df = df.dropna(subset=["Item"])

# Step 3:Handling Duplicate Rows in CSV File

print("Duplicate rows:", df.duplicated().sum())

# remove duplicates
df = df.drop_duplicates()

print("Duplicates after removing:", df.duplicated().sum())

# Step 4: Dealing with Outliers
df = df.reset_index(drop=True)
# calculate Q1 and Q3
Q1 = df["Total Spent"].quantile(0.25)
Q3 = df["Total Spent"].quantile(0.75)

# find IQR
IQR = Q3 - Q1

# define lower and upper limits
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# remove outliers
df = df[(df["Total Spent"] >= lower_bound) & (df["Total Spent"] <= upper_bound)]

print("Outliers removed successfully")

# Step 5: Data Type Conversion

# convert numeric columns
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price Per Unit"] = pd.to_numeric(df["Price Per Unit"], errors="coerce")
df["Total Spent"] = pd.to_numeric(df["Total Spent"], errors="coerce")

# convert date column (if available)
df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")

print("Data types after conversion:")
print(df.dtypes)

# Step 6: Feature Engineering

# create a new column: Average Price
df["Average Price"] = df["Total Spent"] / df["Quantity"].replace(0, 1)

# create a new column: Total Items Value (optional example)
df["Total Value"] = df["Quantity"] * df["Price Per Unit"]

print("New features added successfully")
print(df.head())

# Step 7: Encoding Categorical Variables

# convert categorical columns into numeric using one-hot encoding
df = pd.get_dummies(df, columns=["Payment Method", "Location"], drop_first=True)

print("Categorical variables encoded successfully")
print(df.head())

# Step 8: Date and Time Manipulation

# convert to datetime (if not already done)
df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")

# extract useful features from date
df["Year"] = df["Transaction Date"].dt.year
df["Month"] = df["Transaction Date"].dt.month
df["Day"] = df["Transaction Date"].dt.day

print("Date features extracted successfully")
print(df.head())

# Step 9: Save Cleaned Dataset

df.to_csv("data/cleaned_sales.csv", index=False)
print("Cleaned dataset saved successfully")