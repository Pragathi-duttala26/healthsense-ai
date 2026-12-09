import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
days = 180

data = pd.DataFrame({
    "date": pd.date_range(start="2026-01-01", periods=days),
    "heart_rate": rng.normal(75, 8, days).round(1),
    "steps": rng.integers(3000, 14000, days),
    "sleep_hours": rng.uniform(5, 9, days).round(1),
    "oxygen_level": rng.uniform(95, 100, days).round(1)
})

# Introduce unusual patterns for model evaluation
data["simulated_anomaly"] = 0

indices = rng.choice(days, 10, replace=False)

data.loc[indices, "heart_rate"] = rng.integers(110, 145, 10)
data.loc[indices, "sleep_hours"] = rng.uniform(2, 4, 10).round(1)
data.loc[indices, "simulated_anomaly"] = 1

data.to_csv("data/wearable_data.csv", index=False)

print("Dataset generated successfully")
print("Total records:", len(data))
print(data.head())
