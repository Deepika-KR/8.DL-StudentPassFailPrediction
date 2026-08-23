import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib


# ---------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------

data = pd.read_csv("student_data.csv")

print("Dataset loaded successfully!")
print(data.head())

# ---------------------------------------------------------
# 2. SEPARATE INPUT FEATURES AND TARGET
# ---------------------------------------------------------

X = data[["Study_Hours", "Attendance", "Previous_Marks"]]
y = data["Result"]

print("\nInput Features:")
print(X.head())

print("\nTarget:")
print(y.head())

# ---------------------------------------------------------
# 3. SPLIT DATA INTO TRAINING AND TESTING DATA
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data size:", len(X_train))
print("Testing data size:", len(X_test))

# ---------------------------------------------------------
# 4. SCALE THE INPUT DATA
# ---------------------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save scaler for Streamlit application
joblib.dump(scaler, "scaler.pkl")
print("\nData scaling completed.")

# ---------------------------------------------------------
# 5. CREATE DEEP LEARNING MODEL
# ---------------------------------------------------------

model = Sequential([
    Dense(16, activation="relu", input_shape=(3,)),
    Dense(8, activation="relu"),
    Dense(1, activation="sigmoid")
])

# ---------------------------------------------------------
# 6. COMPILE MODEL
# ---------------------------------------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ---------------------------------------------------------
# 7. TRAIN MODEL
# ---------------------------------------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=4,
    validation_split=0.2,
    verbose=1
)

# ---------------------------------------------------------
# 8. EVALUATE MODEL
# ---------------------------------------------------------

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print("\nModel Evaluation")
print("----------------")
print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# ---------------------------------------------------------
# 9. SAVE TRAINED MODEL
# ---------------------------------------------------------

model.save("student_pass_fail_model.keras")

print("\nModel saved successfully!")
print("File: student_pass_fail_model.keras")