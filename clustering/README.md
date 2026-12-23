# SafeRoad - Accident Clustering

## Objective
Group similar road accident records using unsupervised machine learning.

## Dataset
UK Department for Transport STATS19 dataset.

Total records: 513801

## Algorithm
MiniBatch K-Means Clustering

## Number of Clusters
4

## Features Used
- Number of vehicles
- Speed limit
- Accident hour
- Day of week
- Road type
- Junction details
- Light conditions
- Weather conditions
- Road surface conditions
- Urban or rural area

## Results

| Cluster | Accident Records |
|---|---:|
| 0 | 100632 |
| 1 | 114367 |
| 2 | 171768 |
| 3 | 127034 |

## Technologies
Python, Pandas and Scikit-learn.

## Output
Cluster assignments are saved in:
results/clustered_accidents.csv

## Conclusion
The K-Means algorithm grouped accident records into four clusters
based on similarities in road and accident conditions.