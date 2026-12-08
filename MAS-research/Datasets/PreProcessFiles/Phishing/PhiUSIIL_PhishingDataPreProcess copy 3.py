
import pandas as pd
import numpy as np
import random
import os


# ============================================================
# PATHS
# ============================================================

input_file = (
    r"C:\Users\nitin\Documents\GitHub\MAS-research"
    r"\Datasets\UnProcessedData\PhiUSIIL_Phishing_URL_Dataset.csv"
)

output_file = (
    r"C:\Users\nitin\Documents\GitHub\MAS-research"
    r"\Datasets\PhiUSIIL_MISSING_TEST.csv"
)


# ============================================================
# SETTINGS
# ============================================================

SEED = 42
N = 100

# Percentage of feature values to replace with "MISSING"
MISSING_RATE = 0.30


# ============================================================
# RANDOM SEEDS
# ============================================================

random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading dataset...")

df = pd.read_csv(input_file)

# Clean column names
df.columns = df.columns.str.strip()

# Replace infinite values with NaN
df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

# Fill existing missing values
df = df.fillna(0)


# ============================================================
# IDENTIFY LABEL COLUMN
# ============================================================

if "label" in df.columns:
    label_col = "label"
elif "Label" in df.columns:
    label_col = "Label"
else:
    raise ValueError(
        "Could not find the label column. "
        "Expected either 'label' or 'Label'."
    )


# ============================================================
# LABEL CONVERSION
# ============================================================

# PhiUSIIL convention:
#
# Raw label 1 = legitimate
# Raw label 0 = phishing
#
# Our MAS convention:
#
# BENIGN    = 0
# MALICIOUS = 1


def convert_label(x):

    x = str(x).lower().strip()

    # Legitimate -> BENIGN
    if x in [
        "1",
        "legitimate",
        "benign",
        "true",
        "good"
    ]:
        return 0

    # Phishing -> MALICIOUS
    if x in [
        "0",
        "phishing",
        "malicious",
        "false",
        "bad"
    ]:
        return 1

    raise ValueError(
        f"Unrecognized label value: {x!r}"
    )


df["Binary_Label"] = df[label_col].apply(
    convert_label
)


# ============================================================
# CREATE READABLE LABEL
# ============================================================

df["Label"] = df["Binary_Label"].map(
    {
        0: "BENIGN",
        1: "MALICIOUS"
    }
)


# ============================================================
# RANDOM SAMPLE
# ============================================================

if len(df) < N:
    raise ValueError(
        f"Dataset only contains {len(df)} rows, "
        f"but {N} samples were requested."
    )

print(f"Selecting {N} samples...")

test = df.sample(
    n=N,
    random_state=SEED
).reset_index(drop=True)


# ============================================================
# IDENTIFY FEATURE COLUMNS
# ============================================================

# These are NOT evidence features.
# They are labels or metadata and must not be given
# to the MAS agents.

PROTECTED_COLUMNS = {
    label_col,
    "Label",
    "Binary_Label",
    "index",
    "Unnamed: 0"
}


feature_columns = [
    col
    for col in test.columns
    if col not in PROTECTED_COLUMNS
]


if len(feature_columns) == 0:
    raise ValueError(
        "No feature columns were found."
    )


print(f"Number of feature columns: {len(feature_columns)}")


# ============================================================
# CONVERT FEATURE COLUMNS TO OBJECT
# ============================================================

# IMPORTANT:
#
# Some PhiUSIIL features are integers/floats.
# We cannot put the string "MISSING" into an int64/float64
# column without causing pandas errors.
#
# Converting feature columns to object allows us to safely
# mix numbers and the string "MISSING".

for column in feature_columns:
    test[column] = test[column].astype(object)


# ============================================================
# CREATE RANDOM MISSING INFORMATION
# ============================================================

rng = random.Random(SEED)

total_possible_values = (
    len(test) * len(feature_columns)
)

num_missing = int(
    total_possible_values * MISSING_RATE
)


# Create every possible row/feature pair
positions = [
    (row, feature)
    for row in range(len(test))
    for feature in feature_columns
]


# Randomly select positions
missing_positions = rng.sample(
    positions,
    num_missing
)


# Replace selected feature values
with pd.option_context("future.no_silent_downcasting", True):

    for row, feature in missing_positions:
        test.at[row, feature] = "MISSING"


# ============================================================
# REMOVE INTERNAL PROCESSING COLUMNS
# ============================================================

# Binary_Label is useful during preprocessing but should NOT
# be passed to the MAS runner as an additional feature.
#
# The final dataset therefore contains:
#
#   actual features
#   Label
#
# Nothing else.

test = test.drop(
    columns=["Binary_Label"],
    errors="ignore"
)


# ============================================================
# FINAL COLUMN ORDER
# ============================================================

# Put Label at the end.
# This makes the dataset easier for the runner to process.

final_columns = [
    col
    for col in test.columns
    if col != "Label"
]

final_columns.append("Label")

test = test[final_columns]


# ============================================================
# SAVE DATASET
# ============================================================

test.to_csv(
    output_file,
    index=False
)


# ============================================================
# OUTPUT SUMMARY
# ============================================================

print()
print("==============================")
print("MISSING INFORMATION DATASET")
print("==============================")

print(
    f"Samples: {len(test)}"
)

print(
    f"Features: {len(feature_columns)}"
)

print(
    f"Missing rate: {MISSING_RATE * 100:.0f}%"
)

print(
    f"Missing feature values: {num_missing}"
)

print()
print("Label distribution:")

print(
    test["Label"].value_counts()
)

print()
print("Saved to:")

print(output_file)


# ============================================================
# SANITY CHECK
# ============================================================

print()
print("==============================")
print("MISSING INFORMATION CHECK")
print("==============================")


actual_missing = (
    test[feature_columns] == "MISSING"
).sum().sum()


print(
    f"Actual missing values: {actual_missing}"
)

print(
    f"Expected missing values: {num_missing}"
)


if actual_missing == num_missing:
    print(
        "PASS: Missing-information dataset created correctly."
    )
else:
    print(
        "WARNING: Missing-value count does not match."
    )


# ============================================================
# FINAL DATASET CHECK
# ============================================================

print()
print("==============================")
print("FINAL DATASET CHECK")
print("==============================")

print("Final columns:")

for column in test.columns:
    print(f"  {column}")

print()
print(
    f"Total columns: {len(test.columns)}"
)

print()
print(
    "No experiment metadata columns were added."
)

print(
    "Dataset is ready for the MAS runner."
)

