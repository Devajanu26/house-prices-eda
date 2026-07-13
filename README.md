# Advanced EDA & Feature Engineering - House Prices Dataset

## Project Overview
This project demonstrates core data science skills: missing value imputation, outlier detection, and feature engineering using a subset of the Kaggle House Prices dataset.

## What I Did

### 1. Missing Value Handling
- **LotFrontage (17.7% missing)**: Imputed with the median, appropriate for skewed numeric data
- **Alley (93.8% missing)**: Filled with "None" category — NaN here means "no alley access," not a data gap

### 2. Outlier Detection & Treatment
- Used IQR (Interquartile Range) method to identify statistical outliers in LotArea and LotFrontage
- **Capped** outliers at IQR bounds rather than deleting rows, preserving data integrity

### 3. Feature Engineering
Created 3 new predictive features:
- `LotShapeRegular`: Binary flag (1 if regular shape, 0 otherwise)
- `FrontageToAreaRatio`: Lot width-to-size ratio
- `HasAlleyAccess`: Binary flag (1 if alley access exists, 0 otherwise)

## Files
- `eda.ipynb` — Full analysis notebook with markdown explanations
- `train_cleaned_final.csv` — Output dataset (cleaned, outliers capped, new features included)

## Skills Demonstrated
Python (Pandas, NumPy), data cleaning, statistical analysis, feature engineering