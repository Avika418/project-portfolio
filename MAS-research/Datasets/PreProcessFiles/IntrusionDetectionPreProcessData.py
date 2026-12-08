import pandas as pd
import numpy as np


# -------------------------------------------------
# File Paths
# -------------------------------------------------

input_file = r"C:\Users\nitin\Documents\GitHub\MAS-research\Datasets\Intrusion Detection.csv"

output_file = r"C:\Users\nitin\Documents\GitHub\MAS-research\Datasets\CIC_test_samples100.csv"


# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

df = pd.read_csv(input_file)


# -------------------------------------------------
# Clean Columns
# -------------------------------------------------

df.columns = df.columns.str.strip()


# -------------------------------------------------
# Clean Values
# -------------------------------------------------

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.fillna(0)



# -------------------------------------------------
# Save Original Attack Type
# -------------------------------------------------

df["attack_type"] = df["Label"]



# -------------------------------------------------
# Create Binary Label
# -------------------------------------------------

df["Binary_Label"] = df["Label"].apply(
    lambda x: 0 if str(x).upper().strip() == "BENIGN" else 1
)



# -------------------------------------------------
# Convert Label for MAS
# -------------------------------------------------

df["Label"] = df["Binary_Label"].apply(
    lambda x: "MALICIOUS" if x == 1 else "BENIGN"
)



# -------------------------------------------------
# Balanced Sampling
# -------------------------------------------------

benign = df[
    df["Binary_Label"] == 0
].sample(
    n=50,
    random_state=42
)


malicious = df[
    df["Binary_Label"] == 1
].sample(
    n=50,
    random_state=42
)


test_data = pd.concat(
    [
        benign,
        malicious
    ]
)



# Shuffle

test_data = test_data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)



# Save

test_data.to_csv(
    output_file,
    index=False
)


print("Created CIC dataset")
print(test_data["Label"].value_counts())
print(output_file)