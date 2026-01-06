import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -------------------------------
# 1️⃣ Load Prediction CSVs
# -------------------------------
old_static = pd.read_csv("../results/old_static_predictions.csv")
new_static = pd.read_csv("../results/new_static_predictions.csv")
old_video = pd.read_csv("../results/old_video_predictions.csv")
new_video = pd.read_csv("../results/new_video_predictions.csv")

# -------------------------------
# 2️⃣ Define Metric Computation
# -------------------------------
def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return acc, prec, rec, f1

# -------------------------------
# 3️⃣ Prepare Datasets for Metrics
# -------------------------------
datasets = [
    ("Old Model", "Static", old_static["True"], old_static["Old_Pred"]),
    ("New Model", "Static", new_static["True"], new_static["New_Pred"]),
    ("Old Model", "Video", old_video["True"], old_video["Old_Pred"]),
    ("New Model", "Video", new_video["True"], new_video["New_Pred"]),
]

# -------------------------------
# 4️⃣ Compute Metrics
# -------------------------------
metrics_data = []

for model_name, dataset_type, y_true, y_pred in datasets:
    acc, prec, rec, f1 = compute_metrics(y_true, y_pred)
    metrics_data.append([model_name, dataset_type, acc, prec, rec, f1])

# -------------------------------
# 5️⃣ Save Combined Metrics
# -------------------------------
df_metrics = pd.DataFrame(
    metrics_data,
    columns=["Model Type", "Dataset Type", "Accuracy", "Precision", "Recall", "F1-score"]
)

df_metrics.to_csv("../results/combined_metrics.csv", index=False)
print("✅ Combined metrics saved to ../results/combined_metrics.csv")
print(df_metrics)
