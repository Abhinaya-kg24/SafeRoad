
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

# 1. Load dataset
df = pd.read_csv("dataset/Accidents.csv", low_memory=False)

# 2. Extract accident hour
df["hour"] = pd.to_datetime(
    df["time"], format="%H:%M", errors="coerce"
).dt.hour

# 3. Select features and target
numeric_features = [
    "number_of_vehicles",
    "speed_limit",
    "hour"
]

categorical_features = [
    "day_of_week",
    "first_road_class",
    "road_type",
    "junction_detail",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions"
]

features = numeric_features + categorical_features

X = df[features]
y = df["collision_severity"]

# 4. Split into training/validation and testing data
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval,
    test_size=0.2,
    random_state=42,
    stratify=y_trainval
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# 6. Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 7. Create model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# 8. Train using training data
print("\nTraining the model...")
model.fit(X_train, y_train)

# 9. Find the best fatal probability threshold using validation data
val_probabilities = model.predict_proba(X_val)

fatal_index = list(model.classes_).index(1)
fatal_probabilities = val_probabilities[:, fatal_index]

best_threshold = 0.5
best_f1 = -1

for threshold in np.arange(0.05, 0.51, 0.01):
    val_predictions = model.classes_[
        np.argmax(val_probabilities, axis=1)
    ]

    val_predictions[fatal_probabilities >= threshold] = 1

    score = f1_score(
        y_val,
        val_predictions,
        labels=[1],
        average="macro",
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

print("\nSelected fatal threshold:", round(best_threshold, 2))
print("Validation fatal F1-score:", round(best_f1, 4))

# 10. Retrain using training + validation data
print("\nRetraining with training and validation data...")
model.fit(X_trainval, y_trainval)

# 11. Test using the untouched test data
test_probabilities = model.predict_proba(X_test)

test_predictions = model.classes_[
    np.argmax(test_probabilities, axis=1)
]

fatal_probabilities = test_probabilities[:, fatal_index]
test_predictions[fatal_probabilities >= best_threshold] = 1

# 12. Evaluation
print("\nExperiment 5 Accuracy:",
      accuracy_score(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    labels=[1, 2, 3],
    target_names=["Fatal", "Serious", "Slight"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    test_predictions,
    labels=[1, 2, 3]
))

# 13. Save model and threshold together
joblib.dump(
    {
        "model": model,
        "fatal_threshold": best_threshold
    },
    "results/severity_model_experiment5.pkl"
)

print("\nExperiment 5 model saved successfully!")
