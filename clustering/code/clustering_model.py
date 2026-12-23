
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import MiniBatchKMeans

# Load dataset
df = pd.read_csv("clustering/dataset/Accidents.csv")

print("Dataset loaded:", df.shape)

# Select features for clustering
numeric_features = [
    "number_of_vehicles",
    "speed_limit"
]

categorical_features = [
    "day_of_week",
    "road_type",
    "junction_detail",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "urban_or_rural_area"
]

# Extract accident hour
df["hour"] = pd.to_datetime(
    df["time"], format="%H:%M", errors="coerce"
).dt.hour

numeric_features.append("hour")

features = numeric_features + categorical_features
X = df[features].copy()

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Transform data
X_processed = preprocessor.fit_transform(X)

# Train K-Means using a sample
sample_size = min(100000, X_processed.shape[0])

model = MiniBatchKMeans(
    n_clusters=4,
    random_state=42,
    batch_size=2048,
    n_init=3
)

model.fit(X_processed[:sample_size])

# Assign clusters to all records
df["cluster"] = model.predict(X_processed)

# Save results
df.to_csv(
    "clustering/results/clustered_accidents.csv",
    index=False
)

# Display cluster information
print("\nAccident count in each cluster:")
print(df["cluster"].value_counts().sort_index())

print("\nCluster summary:")
print(df.groupby("cluster")[numeric_features].mean().round(2))

print("\nClustering completed successfully!")
