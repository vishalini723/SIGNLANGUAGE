# import numpy as np
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Dropout
# from tensorflow.keras.utils import to_categorical
# import os
# import pandas as pd

# # Load word sequences
# data = np.load("../processed/word_landmarks.npy", allow_pickle=True).item()
# X = data["X"]  # shape: (samples, 30, 63)
# y = data["y"]  # shape: (samples,)

# # --------- Data Augmentation ---------
# def augment_sequence(seq):
#     """Flip x-axis to mirror hand gesture"""
#     augmented = []
#     for frame in seq:
#         frame_flipped = frame.copy()
#         # Mirror x coordinates (every 3rd value starting from 0 is x)
#         for i in range(0, len(frame_flipped), 3):
#             frame_flipped[i] = 1 - frame_flipped[i]
#         augmented.append(frame_flipped)
#     return np.array(augmented)

# # Apply augmentation
# X_aug = []
# y_aug = []
# for i in range(len(X)):
#     X_aug.append(X[i])
#     y_aug.append(y[i])
#     X_aug.append(augment_sequence(X[i]))
#     y_aug.append(y[i])

# X_aug = np.array(X_aug)
# y_aug = np.array(y_aug)

# print(f"Original samples: {len(X)}, After augmentation: {len(X_aug)}")

# # --------- Encode labels ---------
# encoder = LabelEncoder()
# y_encoded = encoder.fit_transform(y_aug)
# y_cat = to_categorical(y_encoded)

# # --------- Split dataset ---------
# X_train, X_test, y_train, y_test = train_test_split(X_aug, y_cat, test_size=0.2, random_state=42)

# # --------- Build CNN+LSTM model ---------
# model = Sequential([
#     LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
#     LSTM(64),
#     Dropout(0.3),
#     Dense(64, activation='relu'),
#     Dense(y_cat.shape[1], activation='softmax')
# ])

# model.compile(
#     optimizer='adam',
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# # --------- Train model ---------
# history = model.fit(
#     X_train, y_train,
#     epochs=50,
#     batch_size=4,
#     validation_split=0.2
# )

# # --------- Evaluate ---------
# loss, acc = model.evaluate(X_test, y_test)
# print("New CNN+LSTM Model Accuracy (Augmented):", acc)

# # --------- Save model and encoder ---------
# model.save("../models/cnn_lstm_model_augmented.h5")
# np.save("../models/label_encoder_augmented.npy", encoder.classes_)

# # --------- Save predictions for SPSS ---------
# y_pred = model.predict(X_test)
# y_true_labels = encoder.inverse_transform(np.argmax(y_test, axis=1))
# y_pred_labels = encoder.inverse_transform(np.argmax(y_pred, axis=1))

# df = pd.DataFrame({
#     "True": y_true_labels,
#     "Predicted": y_pred_labels
# })
# os.makedirs("../results", exist_ok=True)
# df.to_csv("../results/spss_data_augmented.csv", index=False)

# print("Predictions saved to results/spss_data_augmented.csv")



import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.utils import to_categorical

os.makedirs("../results", exist_ok=True)
os.makedirs("../models", exist_ok=True)


# -------------------------------
# 2️⃣ New CNN+LSTM Model (Word Gestures, Augmented)
# -------------------------------
data_new = np.load("../processed/word_landmarks.npy", allow_pickle=True).item()
X_new = data_new["X"]  # shape: (samples, 30, 63)
y_new = data_new["y"]

def augment_sequence(seq):
    augmented = []
    for frame in seq:
        frame_flipped = frame.copy()
        for i in range(0, len(frame_flipped), 3):
            frame_flipped[i] = 1 - frame_flipped[i]
        augmented.append(frame_flipped)
    return np.array(augmented)

X_aug = []
y_aug = []
for i in range(len(X_new)):
    X_aug.append(X_new[i])
    y_aug.append(y_new[i])
    X_aug.append(augment_sequence(X_new[i]))
    y_aug.append(y_new[i])

X_aug = np.array(X_aug)
y_aug = np.array(y_aug)

encoder_new = LabelEncoder()
y_new_encoded = encoder_new.fit_transform(y_aug)
y_new_cat = to_categorical(y_new_encoded)

X_train_new, X_test_new, y_train_new, y_test_new = train_test_split(X_aug, y_new_cat, test_size=0.2, random_state=42)

model_new = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X_train_new.shape[1], X_train_new.shape[2])),
    LSTM(64),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(y_new_cat.shape[1], activation='softmax')
])

model_new.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model_new.fit(X_train_new, y_train_new, epochs=50, batch_size=4, validation_split=0.2)

loss_new, acc_new = model_new.evaluate(X_test_new, y_test_new)
print("New CNN+LSTM Model Accuracy (Augmented):", acc_new)

model_new.save("../models/cnn_lstm_model_augmented.h5")
np.save("../models/label_encoder_augmented.npy", encoder_new.classes_)

y_test_new_labels = encoder_new.inverse_transform(np.argmax(y_test_new, axis=1))
y_pred_new_labels = encoder_new.inverse_transform(np.argmax(model_new.predict(X_test_new), axis=1))

df_new_static = pd.DataFrame({
    "Image": [f"word_{i}" for i in range(len(y_test_new_labels))],
    "True": y_test_new_labels,
    "New_Pred": y_pred_new_labels
})
df_new_static.to_csv("../results/new_static_predictions.csv", index=False)
print("New Model predictions saved to ../results/new_static_predictions.csv")

