# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, Dropout
# from tensorflow.keras.utils import to_categorical

# data = np.load("../processed/alphabet_landmarks.npy", allow_pickle=True).item()
# X = data["X"]
# y = data["y"]

# encoder = LabelEncoder()
# y_encoded = encoder.fit_transform(y)
# y_cat = to_categorical(y_encoded)

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_cat, test_size=0.2, random_state=42
# )

# model = Sequential([
#     Dense(256, activation='relu', input_shape=(63,)),
#     Dropout(0.3),
#     Dense(128, activation='relu'),
#     Dense(y_cat.shape[1], activation='softmax')
# ])

# model.compile(
#     optimizer='adam',
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# history = model.fit(
#     X_train, y_train,
#     epochs=25,
#     batch_size=32,
#     validation_split=0.2
# )

# loss, acc = model.evaluate(X_test, y_test)
# print("Old Model Accuracy:", acc)

# model.save("../models/old_cnn_model.h5")




import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -------------------------------
# 1️⃣ Load Data
# -------------------------------
data = np.load("../processed/alphabet_landmarks.npy", allow_pickle=True).item()
X = data["X"]
y = data["y"]

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42
)

# -------------------------------
# 2️⃣ Define Old CNN Model
# -------------------------------
model = Sequential([
    Dense(256, activation='relu', input_shape=(63,)),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dense(y_cat.shape[1], activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# 3️⃣ Train Old CNN Model
# -------------------------------
history = model.fit(
    X_train, y_train,
    epochs=25,
    batch_size=32,
    validation_split=0.2
)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print("Old Model Accuracy:", acc)

# Save model
model.save("../models/old_cnn_model.h5")

# -------------------------------
# 4️⃣ Generate Predictions for Metrics
# -------------------------------
y_test_labels = encoder.inverse_transform(np.argmax(y_test, axis=1))
y_pred_labels = encoder.inverse_transform(np.argmax(model.predict(X_test), axis=1))

# Save predictions for SPSS / metrics
df_old_static = pd.DataFrame({
    "Image": [f"image_{i}" for i in range(len(y_test_labels))],
    "True": y_test_labels,
    "Old_Pred": y_pred_labels
})

df_old_static.to_csv("../results/old_static_predictions.csv", index=False)
print("\n✅ Old Model predictions saved to ../results/old_static_predictions.csv")

# -------------------------------
# 5️⃣ Compute Metrics
# -------------------------------
acc = accuracy_score(y_test_labels, y_pred_labels)
prec = precision_score(y_test_labels, y_pred_labels, average="weighted")
rec = recall_score(y_test_labels, y_pred_labels, average="weighted")
f1 = f1_score(y_test_labels, y_pred_labels, average="weighted")

print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1-score: {f1:.4f}")
