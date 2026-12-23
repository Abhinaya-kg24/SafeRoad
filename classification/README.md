# SafeRoad - Accident Severity Classification

## Objective
Classify road accidents into three severity categories using machine learning.

## Dataset
UK Department for Transport STATS19 collision dataset.

Target column: collision_severity

- 1 = Fatal
- 2 = Serious
- 3 = Slight

## Algorithm
Random Forest Classifier

## Input Features
- Number of vehicles
- Speed limit
- Accident hour
- Day of week
- Road class and road type
- Junction details
- Light conditions
- Weather conditions
- Road surface conditions

## Experiments

| Experiment | Accuracy | Fatal Recall |
|---|---:|---:|
| 1 - Balanced | 53.83% | 18% |
| 2 - Unbalanced | 71.99% | 1% |
| 3 - Tuned Random Forest | 54.66% | 53% |
| 4 - Custom Class Weights | 73.40% | 1% |
| 5 - Threshold Tuning | 54.66% | 53% |

## Best Fatal Detection
Experiments 3 and 5 achieved 53% fatal recall.

Fatal precision was 4%, showing that further improvement is required.

## Technologies
Python, Pandas, NumPy, Scikit-learn and Joblib.

## Limitation
This is a historical accident severity classification model, not a real-time accident prediction system.