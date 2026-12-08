"""Run the collaborative MAS against the intrusion-detection test set.

This version follows the phishing runner's output format and workflow while
using CICFlowMeter network-flow features and the intrusion team configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from json import JSONDecoder
from pathlib import Path
from typing import Any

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
MAX_RETRIES = 5
MIN_DELAY = 0
MAX_DELAY = 240

random.seed(SEED)
np.random.seed(SEED)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "Datasets" / "ReadyToUseData" / "Intrusion" / "CIC_test_samples100.csv"
DEFAULT_TEAM = REPO_ROOT / "Teams" / "Intrusion" / "CollaborativeMAS.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "CollaborativeMAS_results.csv"


def convert_to_binary(label: Any) -> str | None:
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return None

    value = str(label).strip().upper()
    if "BENIGN" in value or value in {"0", "NORMAL", "FALSE"}:
        return "BENIGN"
    if "MALICIOUS" in value or value in {"1", "ATTACK", "TRUE", "-1"}:
        return "MALICIOUS"
    return None


def normalize_confidence(value: Any) -> float | None:
    try:
        confidence = float(str(value).replace("%", "").strip())
        if confidence > 1:
            confidence /= 100
        return round(max(0.0, min(1.0, confidence)), 3)
    except (TypeError, ValueError):
        return None


def extract_json(text: str | None) -> dict[str, Any] | None:
    """Extract the last valid JSON object from an agent response."""
    if not text:
        return None

    cleaned = str(text).replace("```json", "").replace("```", "").strip()
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass

    decoder = JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for position, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[position:])
            if isinstance(value, dict):
                candidates.append(value)
        except json.JSONDecodeError:
            continue
    return candidates[-1] if candidates else None


def get_judge_output(messages: list[Any]) -> str | None:
    for message in reversed(messages):
        content = str(getattr(message, "content", message))
        lower = content.lower()
        if "classification" in lower and "confidence" in lower:
            return content
    return None


def clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


async def run_team_with_retry(team: Any, task: str) -> Any:
    for attempt in range(MAX_RETRIES):
        try:
            return await team.run(task=task)
        except Exception as exc:
            print("\n" + "=" * 80)
            print("API ERROR")
            print("=" * 80)
            print(exc)
            if attempt < MAX_RETRIES - 1:
                wait = min(15 * (attempt + 1), 60)
                print(f"Retrying in {wait}s...")
                await asyncio.sleep(wait)
            else:
                raise


async def analyze_flow(
    team: Any,
    dataset_name: str,
    row_number: int,
    row: pd.Series,
) -> dict[str, Any]:
    started = time.time()

    true_label = row.get("Label", row.get("Result"))
    true_binary = convert_to_binary(true_label)

    leakage_columns = {
        "FILENAME", "Label", "label", "Binary_Label", "binary_label",
        "attack_type", "Class", "class", "id", "Result",
        "malicious_score", "benign_score",
    }

    # Keep every non-label CICFlowMeter feature, matching the phishing runner's
    # use of all important input features while preventing label leakage.
    flow = {
        str(column): clean_value(value)
        for column, value in row.items()
        if column not in leakage_columns
    }

    task = f"""
Analyze this network flow using a collaborative cybersecurity multi-agent system.

Flow features:
{json.dumps(flow, indent=2, default=str)}

Agent responsibilities:
- Perceptual Agent: extract objective observations from the flow features; do not classify.
- Cognitive Agent: weigh indicators of normal traffic and attack behavior; do not make the final decision.
- Communicative Agent: reconcile the findings and summarize the evidence for the Judge.
- Judge Agent: provide the final binary classification.

Rules:
- Classify as BENIGN when the complete feature pattern is consistent with ordinary network traffic.
- Classify as MALICIOUS when the complete feature pattern shows coherent evidence of scanning,
  denial of service, brute force, botnet activity, infiltration, web attack, or another attack.
- For this CICFlowMeter dataset, a PortScan may appear as a very short, sparse flow with tiny
  repeated payloads, high packet rates caused by short duration, balanced directional rates,
  and PSH activity even when SYN and ACK flags are zero. Treat this as combined evidence only;
  no single feature is sufficient.
- Do not use the hidden label, attack_type, or any other ground-truth field.
- Do not convert missing values into zero.
- Do not reveal chain-of-thought.

Return JSON only with exactly these keys:
{{
  "classification": "BENIGN" or "MALICIOUS",
  "confidence": number from 0 to 1,
  "key_evidence": "brief evidence summary",
  "final_reasoning": "brief reasoning summary",
  "agent_agreement": "brief agreement summary"
}}
"""

    result = await run_team_with_retry(team, task)
    messages = list(getattr(result, "messages", []))
    runtime = time.time() - started

    print("\n" + "=" * 80)
    print("TEAM CONVERSATION")
    print("=" * 80)
    for message in messages:
        print(f"\n[{getattr(message, 'source', 'unknown')}]")
        print(getattr(message, "content", message))

    total_message_chars = sum(
        len(str(getattr(message, "content", message))) for message in messages
    )
    estimated_message_tokens = total_message_chars // 4

    judge_output = get_judge_output(messages)
    print("\n" + "=" * 80)
    print("RAW JUDGE OUTPUT")
    print("=" * 80)
    print(judge_output)

    judge = extract_json(judge_output) or {}
    classification = str(judge.get("classification", "")).upper().strip() or None
    predicted_binary = convert_to_binary(classification)
    confidence = normalize_confidence(judge.get("confidence"))

    false_positive = true_binary == "BENIGN" and predicted_binary == "MALICIOUS"
    false_negative = true_binary == "MALICIOUS" and predicted_binary == "BENIGN"

    return {
        "dataset": dataset_name,
        "row": row_number,
        "true_label": true_label,
        "true_binary": true_binary,
        "classification": classification,
        "predicted_binary": predicted_binary,
        "correct": predicted_binary == true_binary if predicted_binary else None,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "runtime_seconds": round(runtime, 3),
        "architecture": "Collaborative",
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "max_messages": MAX_MESSAGES,
        "token_budget": TOTAL_TOKEN_BUDGET,
        "seed": SEED,
        "num_messages": len(messages),
        "message_characters": total_message_chars,
        "estimated_message_tokens": estimated_message_tokens,
        "confidence": confidence,
        "agent_agreement": judge.get("agent_agreement", ""),
        "evidence_summary": judge.get("key_evidence", judge.get("evidence_summary", "")),
        "final_reasoning": judge.get("final_reasoning", judge.get("reasoning", "")),
    }


def append_result(output_file: Path, result: dict[str, Any]) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(
        output_file,
        mode="a",
        header=not output_file.exists(),
        index=False,
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run the collaborative intrusion-detection MAS.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--team", type=Path, default=DEFAULT_TEAM)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(f"Intrusion dataset not found: {args.dataset}")
    if not args.team.exists():
        raise FileNotFoundError(f"Intrusion team configuration not found: {args.team}")

    df = pd.read_csv(args.dataset)
    if args.limit is not None:
        df = df.head(args.limit)

    with args.team.open("r", encoding="utf-8") as file:
        team = ComponentLoader.load_component(json.load(file))

    dataset_name = args.dataset.stem
    print(f"Dataset size: {len(df)}")
    print(f"Saving to:\n{args.output}")

    for index, row in df.iterrows():
        print(f"\nAnalyzing sample {index + 1}/{len(df)}")
        try:
            result = await analyze_flow(team, dataset_name, int(index), row)
        except Exception as exc:
            print("FAILED:", exc)
            result = {
                "dataset": dataset_name,
                "row": int(index),
                "classification": None,
                "correct": None,
                "final_reasoning": str(exc),
            }

        append_result(args.output, result)
        print(
            f"Prediction: {result.get('classification')} | "
            f"truth: {result.get('true_binary')} | "
            f"correct: {result.get('correct')}"
        )

        if index < len(df) - 1:
            delay = min(MIN_DELAY + int(index) * 2, MAX_DELAY)
            print(f"Cooldown: {delay}s")
            await asyncio.sleep(delay)

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)
    print(args.output)


if __name__ == "__main__":
    asyncio.run(main())
