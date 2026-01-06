import pandas as pd

# ------------------------------
# INPUT: prediction results
# ------------------------------
# Modify paths if needed

old_video_csv = "../results/old_video_predictions.csv"
new_video_csv = "../results/new_video_predictions.csv"

# Load CSVs
old_df = pd.read_csv(old_video_csv)
new_df = pd.read_csv(new_video_csv)

# Ensure same order
assert list(old_df["Video"]) == list(new_df["Video"]), "Video order mismatch!"

# ------------------------------
# BUILD MCNEMAR DATA
# ------------------------------
mcnemar_data = []

for i in range(len(old_df)):
    sample = old_df.loc[i, "Video"]

    true_label = old_df.loc[i, "True"]

    old_pred = old_df.loc[i, "Old_Pred"]
    new_pred = new_df.loc[i, "New_Pred"]

    old_correct = 1 if old_pred == true_label else 0
    new_correct = 1 if new_pred == true_label else 0

    mcnemar_data.append([
        sample,
        old_correct,
        new_correct
    ])

# ------------------------------
# SAVE FOR SPSS
# ------------------------------
df_mcnemar = pd.DataFrame(
    mcnemar_data,
    columns=["Sample", "Old_Correct", "New_Correct"]
)

df_mcnemar.to_csv("../results/mcnemar_video.csv", index=False)

print("McNemar CSV saved → ../results/mcnemar_video.csv")
print(df_mcnemar)
