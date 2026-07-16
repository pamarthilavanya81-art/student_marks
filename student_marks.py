import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Student dataset
data = {
    "study_hours": [2, 3, 4, 5, 6, 7, 8, 9, 10, 1],
    "attendance": [60, 65, 70, 75, 80, 85, 88, 90, 95, 55],
    "marks": [45, 50, 55, 60, 68, 75, 80, 85, 92, 35]
}

# Create DataFrame
df = pd.DataFrame(data)

# Display dataset
print("Student Dataset:")
print(df)

# Input and Output
X = df[["study_hours", "attendance"]]
y = df["marks"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Model Accuracy
accuracy = model.score(X_test, y_test)
print("\nModel Accuracy (R2 Score):", round(accuracy, 4))

# New student data (must be a DataFrame)
new_student = pd.DataFrame({
    "study_hours": [6],
    "attendance": [85]
})

# Predict marks
predicted_marks = model.predict(new_student)

# Display prediction
print("\nNew Student Details")
print("Study Hours :", new_student["study_hours"][0])
print("Attendance  :", new_student["attendance"][0], "%")
print("Predicted Marks :", round(predicted_marks[0], 2))