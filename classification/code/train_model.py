
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Load dataset
df = pd.read_csv("dataset/Accidents.csv", low_memory=False)

# 2. Extract accident hour from time
df["hour"] = pd.to_datetime(
    df["time"], format="%H:%M", errors="coerce"
).dt.hour

# 3. Select input features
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
target = "collision_severity"

X = df[features]
y = df[target]

# 4. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Preprocess input features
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

# 6. Create Random Forest model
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

# 7. Train model
print("\nTraining the classification model...")
model.fit(X_train, y_train)

# 8. Test model
y_pred = model.predict(X_test)

# 9. Evaluate model
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[1, 2, 3],
    target_names=["Fatal", "Serious", "Slight"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[1, 2, 3]))

# 10. Save trained model
joblib.dump(model, "results/severity_model_experiment3.pkl")
print("\nModel saved successfully!")
