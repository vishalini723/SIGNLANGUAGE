import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, TimeDistributed
from tensorflow.keras.utils import to_categorical
import os
import pandas as pd

# Load word sequences
data = np.load("../processed/word_landmarks.npy", allow_pickle=True).item()
X = data["X"]         # shape: (samples, 30, 63)
y = data["y"]         # shape: (samples,)

# Encode labels as integers
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, random_state=42)

# Build CNN+LSTM model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    LSTM(64),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(y_cat.shape[1], activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
history = model.fit(
    X_train, y_train,
    epochs=40,
    batch_size=4,
    validation_split=0.2
)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print("New CNN+LSTM Model Accuracy:", acc)

# Save model and encoder
model.save("../models/cnn_lstm_model.h5")
np.save("../models/label_encoder.npy", encoder.classes_)

# Save predictions for SPSS
y_pred = model.predict(X_test)
y_true_labels = encoder.inverse_transform(np.argmax(y_test, axis=1))
y_pred_labels = encoder.inverse_transform(np.argmax(y_pred, axis=1))

df = pd.DataFrame({
    "True": y_true_labels,
    "Predicted": y_pred_labels
})
os.makedirs("../results", exist_ok=True)
df.to_csv("../results/spss_data.csv", index=False)

print("Predictions saved to results/spss_data.csv")
