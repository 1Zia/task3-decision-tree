import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib

# Load dataset
data = pd.read_csv("Salary_dataset.csv")

# Correct columns
X = data[['YearsExperience']]
y = data['Salary']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = DecisionTreeRegressor()
model.fit(X_train, y_train)

# Evaluate
print("R2 Score:", r2_score(y_test, model.predict(X_test)))

# Save model
joblib.dump(model, "dt_reg.pkl")
