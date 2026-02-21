import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 500

study_hours        = np.random.randint(1, 10, n)
attendance         = np.random.randint(50, 100, n)
assignments        = np.random.randint(40, 100, n)
sleep_hours        = np.random.randint(4, 10, n)
extracurricular    = np.random.randint(0, 2, n)
previous_score     = np.random.randint(40, 100, n)

# Performance: 0=Low, 1=Medium, 2=High
score = (
    study_hours * 3
    + attendance * 0.3
    + assignments * 0.2
    + sleep_hours * 1.5
    + extracurricular * 2
    + previous_score * 0.4
)

performance = pd.cut(score, bins=3, labels=[0, 1, 2]).astype(int)

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "assignments_completed": assignments,
    "sleep_hours": sleep_hours,
    "extracurricular": extracurricular,
    "previous_score": previous_score,
    "performance": performance
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/student_data.csv", index=False)
print(f"Dataset generated: {df.shape}")
print(df.head())
