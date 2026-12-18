import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# 1. Sample Dataset Create panradhu (Missing values oda)
data = {
    'Study_Hours': [2, 3, 4, np.nan, 5, 6, 7, 8, 9, 10],
    'Attendance': [65, 70, 75, 80, np.nan, 85, 88, 90, 92, 95],
    'Department': ['CSE', 'ECE', 'MECH', 'CSE', 'ECE', 'CSE', 'MECH', 'ECE', 'CSE', 'MECH'],
    'Marks': [45, 50, 58, 62, 68, 74, 79, 85, 90, 95]
}

df = pd.DataFrame(data)
print("Original Dataset:")
print(df)

# 2. Missing Values Inspect panradhu
print("\nMissing Values Count:")
print(df.isnull().sum())

# 3. Missing Values Handle panradhu (Mean vechu fill panrom)
df['Study_Hours'] = df['Study_Hours'].fillna(df['Study_Hours'].mean())
df['Attendance'] = df['Attendance'].fillna(df['Attendance'].mean())

print("\nDataset after filling missing values:")
print(df)

# 4. Categorical Column ('Department') Encode panradhu (One-Hot Encoding)
df_encoded = pd.get_dummies(df, columns=['Department'], drop_first=True)
print("\nDataset after encoding Department:")
print(df_encoded)

# 5. Features (X) matrum Target (y) select panradhu
X = df_encoded.drop('Marks', axis=1)
y = df_encoded['Marks']

# 6. Data Split panradhu (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nShapes after splitting:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)