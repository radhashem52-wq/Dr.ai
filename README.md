# DR_AI

## Overview

DR_AI is a deep learning project built in Python (Google Colab notebook)
that uses a neural network to model a regression/classification task on
a cleaned dataset (`dep_clean.csv`). The notebook performs exploratory
data analysis, correlation analysis, and trains a fully connected neural
network using TensorFlow/Keras.

> **Note:** The full dataset and the exact target column are not
> included in the provided file. The notebook reads `dep_clean.csv` from
> `/content/`, which must be supplied by the user.

------------------------------------------------------------------------

## Project Structure

``` text
DR_AI.ipynb          # Main notebook (data loading, EDA, model training)
dep_clean.csv        # Input dataset (not included – must be provided)
```

------------------------------------------------------------------------

## Requirements

Install the following Python packages:

``` bash
pip install numpy pandas seaborn matplotlib tensorflow scikit-learn keras
```

  Library                    Purpose
  -------------------------- ------------------------------------------
  `numpy`                    Numerical operations
  `pandas`                   Data loading and manipulation
  `seaborn` / `matplotlib`   Data visualization (correlation heatmap)
  `tensorflow` / `keras`     Building and training the neural network
  `scikit-learn`             Train/test splitting

------------------------------------------------------------------------

## Workflow

### 1. Imports

The notebook imports the core data science and deep learning libraries:
NumPy, Pandas, Seaborn, Matplotlib, TensorFlow/Keras, and scikit-learn's
`train_test_split`.

### 2. Data Loading

``` python
data = pd.read_csv("/content/dep_clean.csv")
data.shape   # (399, 12)
```

The dataset contains 399 rows and 12 columns after cleaning.

### 3. Exploratory Data Analysis

A correlation heatmap is generated to inspect relationships between
features:

``` python
plt.subplots(figsize=(9, 9))
sns.heatmap(data.corr(), annot=True)
```

This helps identify highly correlated features and select relevant
predictors for the model.

### 4. Model Building (Keras Sequential)

A simple feed-forward neural network is constructed:

``` python
model = Sequential()
model.add(Dense(..., activation=..., input_dim=...))
model.add(Dense(...))
model.compile(...)
```

### 5. Training & Evaluation

The data is split into training and test sets using `train_test_split`,
then the model is trained and evaluated.

------------------------------------------------------------------------

## How to Run

1.  Open `DR_AI.ipynb` in Google Colab or Jupyter Notebook.
2.  Upload `dep_clean.csv` to the `/content/` directory (Colab), or
    adjust the file path.
3.  Run the cells sequentially from top to bottom.

------------------------------------------------------------------------

## Notes & Limitations

-   The provided notebook is a partial/skeleton version: model
    architecture details (number of layers, units, activation functions,
    optimizer, and loss) are not fully specified in the given content.
-   The target variable and full preprocessing steps are not documented
    in the file.
-   GPU acceleration (Colab runtime) is recommended for faster training.

------------------------------------------------------------------------

## Future Improvements

-   Add data preprocessing (scaling and encoding of categorical
    features).
-   Perform feature selection based on the correlation heatmap.
-   Add model evaluation metrics (RMSE, MAE, R², or accuracy, depending
    on the task).
-   Save and export the trained model (`.h5` / SavedModel).
-   Add cross-validation and hyperparameter tuning.

------------------------------------------------------------------------

## License

No license specified. Please add one (e.g., MIT) if the project is
shared publicly.

------------------------------------------------------------------------
**APPLICATIONLINK**

https://loquacious-sprite-9a15fa.netlify.app

-------------------------------------------------------------------------
**Author:** To be added\
**Last Updated:** 2025
