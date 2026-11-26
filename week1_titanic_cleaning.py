"""
ML & AI Course - Week 1
Assignments 1-3 + Mini Project 1: Titanic Survival Prediction - Data Cleaning

Dataset: Kaggle Titanic (train.csv). Put it next to this script, or the script
falls back to a public mirror with the same columns.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove this line if you want plots to pop up in a window
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split

MIRROR = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

# ---------------------------------------------------------------
# Assignment 1: Load a dataset and summarise basic stats
# ---------------------------------------------------------------
path = "train.csv" if os.path.exists("train.csv") else MIRROR
df = pd.read_csv(path)

print("=== Shape ===", df.shape)
print("\n=== Head ===")
print(df.head())
print("\n=== .info() ===")
df.info()
print("\n=== .describe() (numeric) ===")
print(df.describe())
print("\n=== .describe(include='object') ===")
print(df.describe(include="object"))
print("\n=== Missing values per column ===")
print(df.isnull().sum())

# ---------------------------------------------------------------
# Assignment 2: Handle missing data (mean / median / mode imputation)
# ---------------------------------------------------------------
clean = df.copy()

# Age: ~20% missing, right-skewed -> median is safer than mean
clean["Age"] = clean["Age"].fillna(clean["Age"].median())

# Embarked: only 2 missing, categorical -> mode (most frequent)
clean["Embarked"] = clean["Embarked"].fillna(clean["Embarked"].mode()[0])

# Cabin: ~77% missing -> too sparse to impute. Keep a flag, drop the column.
clean["HasCabin"] = clean["Cabin"].notnull().astype(int)
clean = clean.drop(columns=["Cabin"])

# Optional: Fare mean imputation (the Kaggle test set has 1 missing Fare)
if clean["Fare"].isnull().any():
    clean["Fare"] = clean["Fare"].fillna(clean["Fare"].mean())

print("\n=== Missing values after imputation ===")
print(clean.isnull().sum())

# ---------------------------------------------------------------
# Assignment 3: Encode categoricals (LabelEncoder & OneHotEncoder)
# ---------------------------------------------------------------
# Sex -> binary, so LabelEncoder works fine (female=0, male=1)
le = LabelEncoder()
clean["Sex"] = le.fit_transform(clean["Sex"])
print("\nSex mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

# Embarked -> 3 categories with no order, so One-Hot is the right choice
# (LabelEncoder would imply C < Q < S, which is misleading for models)
ohe = OneHotEncoder(drop="first", sparse_output=False)  # drop first avoids redundancy
emb = ohe.fit_transform(clean[["Embarked"]])
emb_df = pd.DataFrame(emb, columns=ohe.get_feature_names_out(["Embarked"]), index=clean.index)
clean = pd.concat([clean.drop(columns=["Embarked"]), emb_df], axis=1)

# Drop identifier / free-text columns that carry no direct signal
clean = clean.drop(columns=["PassengerId", "Name", "Ticket"])

print("\n=== Cleaned dataset ===")
print(clean.head())
clean.info()

# ---------------------------------------------------------------
# Mini Project: Visualise age distribution
# ---------------------------------------------------------------
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.histplot(df["Age"].dropna(), bins=30, kde=True, ax=axes[0], color="steelblue")
axes[0].set_title("Age Distribution (original, missing dropped)")

sns.histplot(data=clean, x="Age", hue="Survived", bins=30, kde=True,
             multiple="layer", ax=axes[1])
axes[1].set_title("Age Distribution after Imputation, by Survival")

plt.tight_layout()
plt.savefig("age_distribution.png", dpi=150)
print("\nSaved age_distribution.png")

# ---------------------------------------------------------------
# Train/Test split (Week 1 topic)
# ---------------------------------------------------------------
X = clean.drop(columns=["Survived"])
y = clean["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
print("Survival rate train/test:", round(y_train.mean(), 3), round(y_test.mean(), 3))

# ---------------------------------------------------------------
# Output cleaned dataset
# ---------------------------------------------------------------
clean.to_csv("titanic_cleaned.csv", index=False)
print("Saved titanic_cleaned.csv")
