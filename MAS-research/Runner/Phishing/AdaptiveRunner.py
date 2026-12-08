import json
import asyncio
import time
import os
import re
import random
import traceback
import uuid

import numpy as np
import pandas as pd

from autogen_core import ComponentLoader


# ============================================================
# Experiment Controls
# ============================================================

SEED = 42

MODEL_NAME = "openai/gpt-oss-20b"

TEMPERATURE = 0.0

MAX_TOKENS = 1500

MAX_MESSAGES = 5

TOTAL_TOKEN_BUDGET = MAX_TOKENS * 4


# ============================================================
# Adaptive Controller Threshold
# ============================================================

# Confidence >= 0.75  -> Collaborative
# Confidence < 0.75  -> Competitive

CONFIDENCE_THRESHOLD = 0.75


MAX_RETRIES = 5


INITIAL_RETRY_DELAY = 5
MAX_RETRY_DELAY = 60


random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# Run identifier
# ============================================================
# Prevents mixing rows from different runs/datasets into the
# same output file's "row" numbering without you noticing.

RUN_ID = uuid.uuid4().hex[:8]


# ============================================================
# Dataset
# ============================================================

DATASET_NAME = "Phishing"


dataset_file = (
    r"C:\Users\nitin\Documents\GitHub\MAS-research"
    r"\Datasets\ReadyToUseData\Phishing_test_samples100.csv"
)


df = pd.read_csv(dataset_file)


# ============================================================
# Debug Settings
# ============================================================

DEBUG = True

PRINT_FIRST_ONLY = False


# ============================================================
# Load MAS Teams
# ============================================================

def load_team(path):
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return ComponentLoader.load_component(config)


adaptive_team = load_team(
    r"C:\Users\nitin\Documents\GitHub\MAS-research\Teams\AdaptiveMAS.json"
)

collaborative_team = load_team(
    r"C:\Users\nitin\Documents\GitHub\MAS-research\Teams\CollaborativeMAS.json"
)

competitive_team = load_team(
    r"C:\Users\nitin\Documents\GitHub\MAS-research\Teams\CompetitiveMAS.json"
)


# ============================================================
# Output
# ============================================================

script_dir = os.path.dirname(os.path.abspath(__file__))

# Each run gets its own file, tagged with dataset size + run id,
# so reruns never silently append onto a stale/older file with
# different row semantics.
output_file = os.path.join(
    script_dir,
    f"AdaptiveMAS_results_{DATASET_NAME}_{len(df)}_{RUN_ID}.csv",
)

# If you specifically want to keep appending to ONE fixed filename
# across runs instead, comment out the line above and uncomment:
# output_file = os.path.join(script_dir, "AdaptiveMAS_results.csv")

# Results are saved after every sample.
# This prevents losing progress if execution stops.


# ============================================================
# Important Features
# ============================================================

IMPORTANT_FEATURES = [
    "URL", "Domain", "URLLength", "DomainLength", "IsDomainIP", "TLD",
    "URLSimilarityIndex", "TLDLegitimateProb", "URLCharProb",
    "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar",
    "NoOfURLRedirect", "HasPasswordField", "HasSubmitButton",
    "HasHiddenFields", "HasExternalFormSubmit", "Bank", "Pay", "Crypto",
    "HasTitle", "DomainTitleMatchScore", "URLTitleMatchScore",
    "NoOfiFrame", "NoOfExternalRef", "NoOfPopup", "IsHTTPS",
    "LineOfCode", "LargestLineLength", "HasFavicon", "IsResponsive",
    "HasSocialNet", "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS",
    "NoOfSelfRef",
]


# ============================================================
# Output Schema (fixed column order for every row written)
# ============================================================

RESULT_COLUMNS = [
    "run_id", "dataset", "row", "true_label", "true_binary",
    "classification", "predicted_binary", "correct",
    "architecture", "selected_architecture",
    "controller_confidence", "controller_reason", "confidence_threshold",
    "controller_latency_seconds", "switching_latency_seconds",
    "switching_overhead_seconds", "runtime_seconds",
    "controller_messages", "final_messages", "total_messages",
    "communication_characters",
    "model", "temperature", "max_tokens", "max_messages",
    "token_budget", "seed",
    "judge_confidence", "evidence_summary", "final_reasoning",
    "error",
]


# ============================================================
# Label Conversion
# ============================================================

def convert_to_binary(label):
    if label is None:
        return "UNKNOWN"
    label = str(label).upper().strip()
    if label in ["0", "BENIGN", "NORMAL", "LEGITIMATE"]:
        return "BENIGN"
    if label in ["1", "MALICIOUS", "PHISHING", "PHISH", "ATTACK"]:
        return "MALICIOUS"
    if "MAL" in label:
        return "MALICIOUS"
    if "PHISH" in label:
        return "MALICIOUS"
    if "BENIGN" in label:
        return "BENIGN"
    return "UNKNOWN"


# ============================================================
# Confidence Normalization
# ============================================================

def normalize_confidence(value):
    try:
        value = float(value)
        if value > 1:
            value = value / 100
        return round(value, 3)
    except Exception:
        return None


# ============================================================
# JSON Extraction
# ============================================================

def extract_json(text):
    if not text:
        return None

    text = str(text)
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    objects = []
    start = None
    depth = 0

    for i, char in enumerate(text):
        if char == "{":
            if depth == 0:
                start = i
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and start is not None:
                block = text[start:i + 1]
                try:
                    objects.append(json.loads(block))
                except Exception:
                    pass

    for obj in reversed(objects):
        if isinstance(obj, dict) and "classification" in obj:
            return obj

    for obj in reversed(objects):
        if isinstance(obj, dict) and "confidence" in obj:
            return obj

    return None


# ============================================================
# Retry Wrapper
# ============================================================

async def run_team_with_retry(team, task):
    delay = INITIAL_RETRY_DELAY

    for attempt in range(MAX_RETRIES):
        try:
            result = await team.run(task=task)
            return result
        except Exception as e:
            print()
            print("=" * 80)
            print("API ERROR")
            print("=" * 80)
            print(e)

            if attempt == MAX_RETRIES - 1:
                raise

            print(f"Retrying in {delay}s...")
            await asyncio.sleep(delay)
            delay = min(delay * 2, MAX_RETRY_DELAY)


# ============================================================
# Dataset Handling
# ============================================================

def get_true_label(row):
    for col in ["Label", "label", "Binary_Label", "Result"]:
        if col in row.index:
            return row[col]
    return "UNKNOWN"


def prepare_features(row):
    clean = row.drop(
        [
            "FILENAME", "Label", "label", "Binary_Label", "binary_label",
            "Class", "class", "attack_type", "id", "Result",
            "malicious_score", "benign_score",
        ],
        errors="ignore",
    )

    features = {
        col: clean[col]
        for col in IMPORTANT_FEATURES
        if col in clean
    }

    return features


# ============================================================
# Controller Parsing
# ============================================================

def get_controller_output(messages):
    for msg in reversed(messages):
        content = str(msg.content)
        lower = content.lower()
        if "confidence" in lower and "evidence_quality" in lower:
            return content
    return ""


def parse_controller(text):
    data = extract_json(text)
    if isinstance(data, dict):
        return (
            normalize_confidence(data.get("confidence")),
            data.get("reason", ""),
        )
    return None, ""


# ============================================================
# Judge Parsing
# ============================================================

def get_judge_output(messages):
    for msg in reversed(messages):
        content = str(msg.content)
        if "classification" in content.lower():
            return content
    return ""


def parse_judge(messages):
    raw = get_judge_output(messages)
    data = extract_json(raw)

    if isinstance(data, dict) and "classification" in data:
        return data

    for msg in reversed(messages):
        data = extract_json(str(msg.content))
        if isinstance(data, dict) and "classification" in data:
            return data

    return {}


# ============================================================
# Analyze One Sample
# ============================================================

async def analyze_flow(index, row):
    total_start = time.time()

    true_label = get_true_label(row)
    true_binary = convert_to_binary(true_label)

    features = prepare_features(row)

    task = f"""

Analyze this cybersecurity sample.

Features:

{features}


You are part of an adaptive cybersecurity MAS.


The Adaptive Controller will determine whether
the final reasoning should use:

1. Collaborative architecture
2. Competitive architecture


Rules:

- Never use dataset labels.
- HTTPS is neutral.
- Website complexity alone is not proof of legitimacy.
- Do not assume domains are safe.
- Focus on:
    * credential collection
    * external form submission
    * payment behavior
    * redirects
    * obfuscation
    * URL anomalies
    * domain impersonation


Return evidence-based analysis only.

"""

    # ========================================================
    # Adaptive Controller
    # ========================================================

    controller_start = time.time()

    controller_result = await run_team_with_retry(adaptive_team, task)

    controller_latency = time.time() - controller_start

    controller_text = get_controller_output(controller_result.messages)

    controller_confidence, controller_reason = parse_controller(controller_text)

    if controller_confidence is None:
        controller_confidence = 0.5

    print("\nController confidence:", controller_confidence)

    # ========================================================
    # Architecture Switching
    # ========================================================

    switch_start = time.time()

    if controller_confidence >= CONFIDENCE_THRESHOLD:
        selected_architecture = "Collaborative"
        print("Selected: Collaborative")
        final_result = await run_team_with_retry(collaborative_team, task)
    else:
        selected_architecture = "Competitive"
        print("Selected: Competitive")
        final_result = await run_team_with_retry(competitive_team, task)

    switching_latency = time.time() - switch_start

    # ========================================================
    # Communication Overhead
    # ========================================================

    controller_messages = len(controller_result.messages)
    final_messages = len(final_result.messages)
    total_messages = controller_messages + final_messages

    total_characters = (
        sum(len(str(m.content)) for m in controller_result.messages)
        + sum(len(str(m.content)) for m in final_result.messages)
    )

    # ========================================================
    # Debug Output
    # ========================================================

    if DEBUG and (not PRINT_FIRST_ONLY or index == 0):
        print()
        print("=" * 80)
        print("FINAL MAS CONVERSATION")
        print("=" * 80)

        for msg in final_result.messages:
            print(f"\n[{msg.source}]")
            print(msg.content)

    # ========================================================
    # Judge Result
    # ========================================================

    judge = parse_judge(final_result.messages)

    classification = str(judge.get("classification", "UNKNOWN")).upper().strip()

    if classification not in ["BENIGN", "MALICIOUS"]:
        classification = "UNKNOWN"

    predicted_binary = convert_to_binary(classification)

    judge_confidence = normalize_confidence(judge.get("confidence"))

    correct = (
        predicted_binary == true_binary
        if predicted_binary != "UNKNOWN"
        else None
    )

    total_runtime = time.time() - total_start

    return {
        "run_id": RUN_ID,
        "dataset": DATASET_NAME,
        "row": index,
        "true_label": true_label,
        "true_binary": true_binary,
        "classification": classification,
        "predicted_binary": predicted_binary,
        "correct": correct,
        "architecture": "Adaptive",
        "selected_architecture": selected_architecture,
        "controller_confidence": controller_confidence,
        "controller_reason": controller_reason,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "controller_latency_seconds": round(controller_latency, 3),
        "switching_latency_seconds": round(switching_latency, 3),
        "switching_overhead_seconds": round(controller_latency + switching_latency, 3),
        "runtime_seconds": round(total_runtime, 3),
        "controller_messages": controller_messages,
        "final_messages": final_messages,
        "total_messages": total_messages,
        "communication_characters": total_characters,
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "max_messages": MAX_MESSAGES,
        "token_budget": TOTAL_TOKEN_BUDGET,
        "seed": SEED,
        "judge_confidence": judge_confidence,
        "evidence_summary": judge.get(
            "key_evidence", judge.get("evidence_summary", "")
        ),
        "final_reasoning": judge.get(
            "reasoning", judge.get("final_reasoning", "")
        ),
        "error": "",
    }


def make_failure_result(index, row, error):
    """Build a full-schema row (with error info) when analyze_flow fails,
    so the CSV never gets a partial/misaligned row."""
    try:
        true_label = get_true_label(row)
        true_binary = convert_to_binary(true_label)
    except Exception:
        true_label = "UNKNOWN"
        true_binary = "UNKNOWN"

    result = {col: None for col in RESULT_COLUMNS}
    result.update({
        "run_id": RUN_ID,
        "dataset": DATASET_NAME,
        "row": index,
        "true_label": true_label,
        "true_binary": true_binary,
        "classification": "UNKNOWN",
        "predicted_binary": "UNKNOWN",
        "correct": None,
        "architecture": "Adaptive",
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "max_messages": MAX_MESSAGES,
        "token_budget": TOTAL_TOKEN_BUDGET,
        "seed": SEED,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "error": f"{type(error).__name__}: {error}",
    })
    return result


# ============================================================
# CSV Append
# ============================================================

def save_result(result):
    df_out = pd.DataFrame([result]).reindex(columns=RESULT_COLUMNS)

    if os.path.exists(output_file):
        df_out.to_csv(output_file, mode="a", header=False, index=False)
    else:
        df_out.to_csv(output_file, index=False)


# ============================================================
# Main Experiment
# ============================================================

async def main():
    print(f"Run ID: {RUN_ID}")
    print(f"Dataset size: {len(df)}")
    print(f"Saving to:\n{output_file}")

    experiment_start = time.time()

    for sample_number, (index, row) in enumerate(df.iterrows(), start=1):
        print(f"\nAnalyzing sample {sample_number}/{len(df)}")

        try:
            result = await analyze_flow(index, row)
        except Exception as e:
            print("FAILED on sample", index, "-", repr(e))
            traceback.print_exc()
            result = make_failure_result(index, row, e)

        # Save after every sample — never let a save error kill the loop
        try:
            save_result(result)
            print("Saved sample", index)
        except Exception as e:
            print("SAVE FAILED for sample", index, "-", repr(e))
            traceback.print_exc()

    total_runtime = time.time() - experiment_start

    print()
    print("=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)

    print("Total runtime:", round(total_runtime, 3), "seconds")
    print("Results:", output_file)


if __name__ == "__main__":
    asyncio.run(main())