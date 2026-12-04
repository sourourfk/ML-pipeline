# Machine Learning Pipeline with Scikit-learn

**Session 7 --- Google Colab practical demonstration**

## 1. Objective

Build a complete classification workflow using the Breast Cancer Wisconsin dataset: raw data → cleaning → transformation → training → validation → evaluation → model saving. This is an educational example, not a clinical diagnostic tool. No GPU is required.

## 2. Import libraries

``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
```

## 3. Load and explore the dataset

``` python
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)
print('Dataset shape:', X.shape)
print('Classes:', data.target_names)
print(y.value_counts())
print('Missing values:', X.isna().sum().sum())
X.head()
```

The dataset contains 569 samples, 30 numerical features, and two classes: malignant (0) and benign (1). The original dataset has no missing values; imputation is included for demonstration.

## 4. Train-test split

``` python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print('Training set:', X_train.shape)
print('Testing set:', X_test.shape)
```

Split before fitting preprocessing to prevent data leakage. Keep the test set untouched until final evaluation.

## 5. Build the pipeline

``` python
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=5000))
])
pipeline
```

  Component            Role
  -------------------- -------------------------------------------------
  SimpleImputer        Replace missing values with the training median
  StandardScaler       Standardize numerical features
  LogisticRegression   Learn to classify observations
  Pipeline             Connect all steps into a single workflow

## 6. Cross-validation

``` python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy')
print('CV scores:', scores)
print('Mean accuracy:', scores.mean())
print('Standard deviation:', scores.std())
```

For each fold, preprocessing is fitted exclusively on that fold's training subset.

## 7. Train the baseline pipeline

``` python
pipeline.fit(X_train, y_train)
```

During `fit()`, the imputer learns medians, the scaler learns means and standard deviations, and the classifier learns its parameters.

## 8. Hyperparameter tuning

``` python
param_grid = {
    'model__C': [0.01, 0.1, 1, 10, 100],
    'scaler': [StandardScaler(), 'passthrough']
}
grid_search = GridSearchCV(pipeline, param_grid, cv=cv,
                           scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)
print('Best parameters:', grid_search.best_params_)
print('Best CV score:', grid_search.best_score_)
best_pipeline = grid_search.best_estimator_
```

The double underscore in `model__C` accesses a parameter of the named pipeline step. GridSearchCV refits the selected configuration on the full training set by default.

## 9. Make predictions

``` python
y_pred = best_pipeline.predict(X_test)
print('Predictions:', y_pred[:10])
print('Actual values:', y_test.values[:10])
```

During `predict()`, preprocessing uses previously learned statistics. No component is retrained.

## 10. Final evaluation

``` python
print('Accuracy:', accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=data.target_names))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=data.target_names, cmap='Blues'
)
plt.show()
```

Evaluate the selected model on the held-out test set. Exact scores depend on execution. Do not use test results to tune the model.

## 11. Save the complete pipeline

``` python
joblib.dump(best_pipeline, 'pipeline.pkl')
```

The artifact includes the fitted preprocessing and classifier.

## 12. Load the pipeline and predict unseen data

``` python
loaded_pipeline = joblib.load('pipeline.pkl')
new_patient = X_test.iloc[[0]]
prediction = loaded_pipeline.predict(new_patient)
print('Predicted class:', data.target_names[prediction[0]])
```

No manual preprocessing is required. Only load trusted Joblib files.

Optional: download the saved pipeline from Colab.

``` python
from google.colab import files
files.download('pipeline.pkl')
```

## 13. With vs. without a pipeline

  Without Pipeline                      With Pipeline
  ------------------------------------- ---------------------------
  Manual transformations                Automatic transformations
  Multiple preprocessing instructions   Single workflow
  Higher risk of leakage                Safer cross-validation
  Separate objects to save              Single artifact
  More complex deployment               Easier deployment

## 14. Student challenge

Build a second pipeline: SimpleImputer → StandardScaler → SelectKBest → RandomForestClassifier.

``` python
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
```

-   Add feature selection with `k=10`.
-   Replace Logistic Regression with Random Forest.
-   Compare pipelines using five-fold cross-validation on training data.
-   Optimize hyperparameters with GridSearchCV.
-   Save the best pipeline using Joblib.
-   Explain whether scaling is necessary for Random Forest.

**Discussion question:** Why should feature selection and preprocessing be included inside the pipeline rather than applied to the entire dataset before cross-validation?
