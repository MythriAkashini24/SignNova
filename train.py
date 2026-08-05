import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

# Create model directory if it doesn't exist
os.makedirs("model", exist_ok=True)

# 1. Load data
df = pd.read_csv("hand_landmarks_data.csv")

# 2. Separate features (X) and labels (y)
X = df.drop("label", axis=1)
y = df["label"]
print("data loaded successfully!")
print("Number of Features expected by Model:", X.shape[1])
# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {acc * 100:.2f}%")

# 6. Save trained model
with open("model/model.p", "wb") as f:
    pickle.dump({"model": model}, f)

print("Model trained and saved successfully to model/model.p!")