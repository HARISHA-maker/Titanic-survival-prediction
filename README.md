# Titanic Survival Prediction – Data Cleaning Project

Mini Project 1 from **Week 1 (ML Fundamentals + Data Preprocessing)** of the Machine Learning & AI course.

The goal is to take the raw Kaggle Titanic dataset and turn it into a clean, numeric dataset that is ready for training a machine learning model.

## Dataset

[Titanic – Machine Learning from Disaster (Kaggle)](https://www.kaggle.com/c/titanic) – 891 passengers, with the target column `Survived` (0 = no, 1 = yes).

## What this project does

1. **Explores the data** with `.head()`, `.info()`, `.describe()` and missing-value counts.
2. **Handles missing data**
   - `Age` (about 20% missing): filled with the **median**, because the distribution is right-skewed.
   - `Embarked` (2 missing): filled with the **mode** (most frequent port).
   - `Cabin` (about 77% missing): too sparse to impute, so it is replaced by a `HasCabin` 0/1 flag and the column is dropped.
3. **Encodes categorical variables**
   - `Sex`: `LabelEncoder` (female = 0, male = 1).
   - `Embarked`: `OneHotEncoder` (with `drop="first"`), giving `Embarked_Q` and `Embarked_S`.
4. **Drops non-informative columns**: `PassengerId`, `Name`, `Ticket`.
5. **Visualizes the age distribution** with Seaborn/Matplotlib, before cleaning and after imputation, split by survival.
6. **Splits the data** into train and test sets (80/20, stratified on `Survived`).
7. **Saves the cleaned dataset** as `titanic_cleaned.csv`.

## Files

| File | Description |
|------|-------------|
| `week1_titanic_cleaning.py` | Full cleaning script (assignments 1–3 + mini project) |
| `titanic_cleaned.csv` | Cleaned output dataset (891 rows, 10 columns, no missing values) |
| `age_distribution.png` | Age distribution plots |

## How to run

```bash
pip install pandas matplotlib seaborn scikit-learn
python week1_titanic_cleaning.py
```

Place Kaggle's `train.csv` in the same folder as the script. If it is not found, the script downloads a public copy with the same columns.

## Key takeaways

- Median imputation is safer than mean when a feature is skewed.
- One-hot encoding avoids implying a false order between unordered categories.
- Stratified splitting keeps the class balance the same in train and test sets.

## Tools used

Python, Pandas, Matplotlib, Seaborn, scikit-learn
