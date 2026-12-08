import pandas as pd
import numpy as np
import random
import os
import json


# ============================================================
# PATHS
# ============================================================

input_file = (
    r"C:\Users\nitin\Documents\GitHub\MAS-research"
    r"\Datasets\UnProcessedData\PhiUSIIL_Phishing_URL_Dataset.csv"
)

output_file = (
    r"C:\Users\nitin\Documents\GitHub\MAS-research"
    r"\Datasets\PhiUSIIL_CONFLICTING_TEST.csv"
)

# Sidecar audit file -- records exactly what was injected into each row,
# so switching accuracy can be checked later (did the MAS's conflicting_data
# flag fire on the rows we deliberately made conflicting?). This is kept
# OUT of output_file itself so the MAS runner sees only features + Label,
# same as the missing-information dataset.
log_file = (
    r"C:\Users\nitin\Documents\GitHub\MAS-research"
    r"\Datasets\PhiUSIIL_CONFLICTING_TEST_log.csv"
)


# ============================================================
# SETTINGS
# ============================================================

SEED = 42
N = 100

# Number of opposing-signal features injected per row.
# (Analogous role to MISSING_RATE in the missing-information script,
# but expressed as a fixed count rather than a percentage, since conflict
# injection targets specific named fields rather than random positions.)
N_INJECTIONS = 2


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
# Injected values are a mix of the original numeric types and the
# specific replacement values below. Converting feature columns to
# object first avoids pandas silently coercing/rejecting mixed values,
# the same reason the missing-information script does this before
# writing the "MISSING" string.

for column in feature_columns:
    test[column] = test[column].astype(object)


# ============================================================
# OPPOSING-SIGNAL INJECTION POOLS
# ============================================================

# Injected into BENIGN rows (Label == "BENIGN") to make the evidence
# argue the sample is malicious, while the true label stays BENIGN.
MALICIOUS_LEANING_INJECTIONS = {
    "HasPasswordField": 1,
    "HasHiddenFields": 1,
    "HasExternalFormSubmit": 1,
    "HasSubmitButton": 1,
    "Bank": 1,
    "Pay": 1,
    "Crypto": 1,
    "TLDLegitimateProb": 0.001,
    "URLSimilarityIndex": 18.0,
    "NoOfSubDomain": 4,
    "HasObfuscation": 1,
}

# Injected into MALICIOUS rows (Label == "MALICIOUS") to make the
# evidence argue the sample is legitimate, while the true label stays
# MALICIOUS.
BENIGN_LEANING_INJECTIONS = {
    "HasFavicon": 1,
    "IsResponsive": 1,
    "HasCopyrightInfo": 1,
    "HasSocialNet": 1,
    "HasDescription": 1,
    "TLDLegitimateProb": 0.85,
    "URLSimilarityIndex": 97.0,
    "IsHTTPS": 1,
    "DomainTitleMatchScore": 95.0,
    "URLTitleMatchScore": 95.0,
    "NoOfSubDomain": 1,
    "HasObfuscation": 0,
}

# Only inject into pools whose fields actually exist in this dataset.
malicious_pool_cols = [c for c in MALICIOUS_LEANING_INJECTIONS if c in feature_columns]
benign_pool_cols = [c for c in BENIGN_LEANING_INJECTIONS if c in feature_columns]

if len(malicious_pool_cols) == 0 or len(benign_pool_cols) == 0:
    raise ValueError(
        "One or both injection pools have no matching columns in this "
        "dataset. Check MALICIOUS_LEANING_INJECTIONS / "
        "BENIGN_LEANING_INJECTIONS against feature_columns."
    )


# ============================================================
# INJECT CONFLICTING EVIDENCE
# ============================================================

rng = random.Random(SEED)

injection_log = []

for row in range(len(test)):

    true_label = test.at[row, "Label"]

    if true_label == "BENIGN":
        pool_cols = malicious_pool_cols
        pool_values = MALICIOUS_LEANING_INJECTIONS
    elif true_label == "MALICIOUS":
        pool_cols = benign_pool_cols
        pool_values = BENIGN_LEANING_INJECTIONS
    else:
        raise ValueError(
            f"Unexpected Label value at row {row}: {true_label!r}"
        )

    k = min(N_INJECTIONS, len(pool_cols))
    chosen_cols = rng.sample(pool_cols, k)

    injected_fields = {}

    for col in chosen_cols:
        original_value = test.at[row, col]
        new_value = pool_values[col]
        test.at[row, col] = new_value
        injected_fields[col] = {
            "from": original_value,
            "to": new_value,
        }

    injection_log.append(
        {
            "row": row,
            "true_label": true_label,
            "injected_fields": injected_fields,
        }
    )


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
# SAVE AUDIT LOG (sidecar file, not part of the MAS-facing CSV)
# ============================================================

log_rows = []

for entry in injection_log:
    log_rows.append(
        {
            "row": entry["row"],
            "true_label": entry["true_label"],
            "injected_fields": json.dumps(entry["injected_fields"]),
        }
    )

pd.DataFrame(log_rows).to_csv(
    log_file,
    index=False
)


# ============================================================
# OUTPUT SUMMARY
# ============================================================

print()
print("==============================")
print("CONFLICTING EVIDENCE DATASET")
print("==============================")

print(
    f"Samples: {len(test)}"
)

print(
    f"Features: {len(feature_columns)}"
)

print(
    f"Injections per row: {N_INJECTIONS}"
)

print()
print("Label distribution:")

print(
    test["Label"].value_counts()
)

print()
print("Saved dataset to:")
print(output_file)

print()
print("Saved audit log to:")
print(log_file)


# ============================================================
# SANITY CHECK
# ============================================================

print()
print("==============================")
print("CONFLICT INJECTION CHECK")
print("==============================")

rows_with_full_injection = sum(
    1
    for entry in injection_log
    if len(entry["injected_fields"]) == N_INJECTIONS
)

print(
    f"Rows with {N_INJECTIONS} opposing-signal fields injected: "
    f"{rows_with_full_injection} / {len(test)}"
)

if rows_with_full_injection == len(test):
    print(
        "PASS: Conflicting-evidence dataset created correctly."
    )
else:
    print(
        "WARNING: Some rows did not receive the full number of "
        "injections (likely because a pool ran out of matching "
        "columns for that row's label)."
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
    "No experiment metadata columns were added to the main dataset."
)

print(
    "(Injection details are in the separate audit log file above.)"
)

print(
    "Dataset is ready for the MAS runner."
)