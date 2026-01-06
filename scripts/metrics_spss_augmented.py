import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Manually create true labels based on test video names
y_true = ["hello", "no", "sorry", "thankyou", "yes"]

# Predicted labels from augmented video test
y_pred = ["hello", "thankyou", "yes", "thankyou", "yes"]  # replace with your actual predictions

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="weighted")
recall = recall_score(y_true, y_pred, average="weighted")
f1 = f1_score(y_true, y_pred, average="weighted")

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

# Save metrics for SPSS
metrics_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1"],
    "Value": [accuracy, precision, recall, f1]
})
metrics_df.to_csv("../results/metrics_spss_augmented.csv", index=False)
print("Metrics saved to results/metrics_spss_augmented.csv")
