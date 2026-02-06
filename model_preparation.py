import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

# Load data
data = pd.read_csv("C:/Users/use/Desktop/clean.csv")

# Features & target
X = data["web"].astype(str)     # safety: no NaN / non-string
y = data["score"]

# Pipeline
pipe = Pipeline([
    ("vect", TfidfVectorizer(max_features=15000)),
    ("lo", LogisticRegression(
        random_state=42,
        class_weight="balanced",
        max_iter=1000
    ))
])

# Train
pipe.fit(X, y)

# Save model
joblib.dump(pipe, "model.pkl")
print("✅ Model saved successfully")

