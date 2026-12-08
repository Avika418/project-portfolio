"""Run the adaptive MAS against the intrusion-detection test set."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from autogen_core import ComponentLoader

from CollaborativeRunner import (
    DEFAULT_DATASET,
    REPO_ROOT,
    MAX_MESSAGES,
    MAX_TOKENS,
    MODEL_NAME,
    SEED,
    TEMPERATURE,
    TOTAL_TOKEN_BUDGET,
    append_result,
    clean_value,
    convert_to_binary,
    extract_json,
    normalize_confidence,
    run_team_with_retry,
)


CONFIDENCE_THRESHOLD = 0.75
DEFAULT_ADAPTIVE_TEAM = REPO_ROOT / "Teams" / "Intrusion" / "AdaptiveMAS.json"
DEFAULT_COLLABORATIVE_TEAM = REPO_ROOT / "Teams" / "Intrusion" / "CollaborativeMAS.json"
DEFAULT_COMPETITIVE_TEAM = REPO_ROOT / "Teams" / "Intrusion" / "CompetitiveMAS.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "AdaptiveMAS_results.csv"


def get_label(row: pd.Series) -> Any:
    for column in ("Label", "label", "Binary_Label", "Result"):
        if column in row.index:
            return row[column]
    return "UNKNOWN"


def prepare_features(row: pd.Series) -> dict[str, Any]:
    leakage_columns = {
        "FILENAME", "Label", "label", "Binary_Label", "binary_label",
        "Class", "class", "attack_type", "id", "Result",
        "malicious_score", "benign_score",
    }
    return {
        str(column): clean_value(value)
        for column, value in row.items()
        if column not in leakage_columns
    }


def parse_controller(messages: list[Any]) -> tuple[float | None, str]:
    for message in reversed(messages):
        data = extract_json(str(getattr(message, "content", message)))
        if isinstance(data, dict) and "confidence" in data:
            return (
                normalize_confidence(data.get("confidence")),
                str(data.get("reason", "")),
            )
    return None, ""


def parse_judge(messages: list[Any]) -> dict[str, Any]:
    for message in reversed(messages):
        data = extract_json(str(getattr(message, "content", message)))
        if isinstance(data, dict) and "classification" in data:
            return data
    return {}


def print_messages(title: str, messages: list[Any]) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    for message in messages:
        print(f"\n[{getattr(message, 'source', 'unknown')}]")
        print(getattr(message, "content", message))


async def analyze_flow(
    adaptive_team: Any,
    collaborative_team: Any,
    competitive_team: Any,
    dataset_name: str,
    run_id: str,
    row_number: int,
    row: pd.Series,
) -> dict[str, Any]:
    started = time.time()
    true_label = get_label(row)
    true_binary = convert_to_binary(true_label)
    features = prepare_features(row)

    controller_task = f"""
Analyze this network flow using an adaptive cybersecurity multi-agent system.

Flow features:
{json.dumps(features, indent=2, default=str)}

The Adaptive Controller must decide whether the final analysis should use:
1. Collaborative architecture, where agents combine their findings.
2. Competitive architecture, where agents debate opposing classifications.

Use collaborative reasoning when the evidence is clear and consistent.
Use competitive reasoning when indicators conflict, evidence is ambiguous, or uncertainty is high.

Rules:
- Never use the hidden label, attack_type, or any other ground-truth field.
- Do not convert missing values into zero.
- For this CICFlowMeter dataset, a PortScan may appear as a very short, sparse flow with one
  forward and one backward packet, tiny repeated payloads, high rates caused by short duration,
  balanced directional rates, and PSH activity even when SYN and ACK are zero.
- Do not infer an attack from one weak feature alone.
- Do not reveal chain-of-thought.

For the controller, return JSON containing:
{{"confidence": number from 0 to 1, "evidence_quality": "LOW|MEDIUM|HIGH", "route": "COLLABORATIVE|COMPETITIVE", "reason": "brief reason"}}
"""

    controller_start = time.time()
    controller_result = await run_team_with_retry(adaptive_team, controller_task)
    controller_latency = time.time() - controller_start
    controller_messages = list(getattr(controller_result, "messages", []))
    controller_confidence, controller_reason = parse_controller(controller_messages)
    if controller_confidence is None:
        controller_confidence = 0.5

    if controller_confidence >= CONFIDENCE_THRESHOLD:
        selected_architecture = "Collaborative"
        selected_team = collaborative_team
    else:
        selected_architecture = "Competitive"
        selected_team = competitive_team

    switch_start = time.time()
    final_task = f"""
Analyze this network flow using a cybersecurity multi-agent system.

Flow features:
{json.dumps(features, indent=2, default=str)}

Rules:
- Return a final classification of exactly BENIGN or MALICIOUS.
- Never use Label, label, Binary_Label, attack_type, Result, or any other ground-truth field.
- Do not convert missing values into zero.
- For this CICFlowMeter dataset, PortScan may appear as a very short sparse flow with one
  forward and one backward packet, tiny payloads, high rates caused by short duration,
  balanced directional rates, and PSH activity even when SYN and ACK are zero.
- Treat that as combined evidence only; no single feature is sufficient.
- Consider benign alternatives such as DNS, HTTP, HTTPS, UDP, short application messages,
  and incomplete captures.
- Do not reveal chain-of-thought.

The final Judge must return JSON only with exactly these keys:
{{
  "classification": "BENIGN" or "MALICIOUS",
  "confidence": number from 0 to 1,
  "key_evidence": "brief evidence summary",
  "final_reasoning": "brief reasoning summary",
  "agent_agreement": "brief agreement summary"
}}
"""

    final_result = await run_team_with_retry(selected_team, final_task)
    switching_latency = time.time() - switch_start
    final_messages = list(getattr(final_result, "messages", []))
    judge = parse_judge(final_messages)

    classification = str(judge.get("classification", "UNKNOWN")).upper().strip()
    if classification not in {"BENIGN", "MALICIOUS"}:
        classification = "UNKNOWN"
    predicted_binary = convert_to_binary(classification)

    total_messages = controller_messages + final_messages
    total_characters = sum(
        len(str(getattr(message, "content", message)))
        for message in total_messages
    )

    print_messages("CONTROLLER CONVERSATION", controller_messages)
    print_messages("SELECTED TEAM CONVERSATION", final_messages)

    return {
        "run_id": run_id,
        "dataset": dataset_name,
        "row": row_number,
        "true_label": true_label,
        "true_binary": true_binary,
        "classification": classification,
        "predicted_binary": predicted_binary,
        "correct": predicted_binary == true_binary if predicted_binary else None,
        "false_positive": true_binary == "BENIGN" and predicted_binary == "MALICIOUS",
        "false_negative": true_binary == "MALICIOUS" and predicted_binary == "BENIGN",
        "architecture": "Adaptive",
        "selected_architecture": selected_architecture,
        "controller_confidence": controller_confidence,
        "controller_reason": controller_reason,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "controller_latency_seconds": round(controller_latency, 3),
        "switching_latency_seconds": round(switching_latency, 3),
        "switching_overhead_seconds": round(controller_latency + switching_latency, 3),
        "runtime_seconds": round(time.time() - started, 3),
        "controller_messages": len(controller_messages),
        "final_messages": len(final_messages),
        "total_messages": len(total_messages),
        "communication_characters": total_characters,
        "estimated_message_tokens": total_characters // 4,
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "max_messages": MAX_MESSAGES,
        "token_budget": TOTAL_TOKEN_BUDGET,
        "seed": SEED,
        "confidence": normalize_confidence(judge.get("confidence")),
        "agent_agreement": judge.get("agent_agreement", ""),
        "evidence_summary": judge.get("key_evidence", judge.get("evidence_summary", "")),
        "final_reasoning": judge.get("final_reasoning", judge.get("reasoning", "")),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run the adaptive intrusion-detection MAS.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--adaptive-team", type=Path, default=DEFAULT_ADAPTIVE_TEAM)
    parser.add_argument("--collaborative-team", type=Path, default=DEFAULT_COLLABORATIVE_TEAM)
    parser.add_argument("--competitive-team", type=Path, default=DEFAULT_COMPETITIVE_TEAM)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    for path in (args.dataset, args.adaptive_team, args.collaborative_team, args.competitive_team):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    df = pd.read_csv(args.dataset)
    if args.limit is not None:
        df = df.head(args.limit)

    def load_team(path: Path) -> Any:
        with path.open("r", encoding="utf-8") as file:
            return ComponentLoader.load_component(json.load(file))

    adaptive_team = load_team(args.adaptive_team)
    collaborative_team = load_team(args.collaborative_team)
    competitive_team = load_team(args.competitive_team)
    run_id = uuid.uuid4().hex[:8]

    print(f"Dataset size: {len(df)}")
    print(f"Run ID: {run_id}")
    print(f"Saving to: {args.output}")

    for index, row in df.iterrows():
        print(f"\n[{index + 1}/{len(df)}] analyzing intrusion flow adaptively")
        result = await analyze_flow(
            adaptive_team,
            collaborative_team,
            competitive_team,
            args.dataset.stem,
            run_id,
            int(index),
            row,
        )
        append_result(args.output, result)
        print(
            f"Selected: {result['selected_architecture']} | "
            f"Prediction: {result['classification']} | "
            f"correct: {result['correct']}"
        )

    print(f"\nExperiment complete. Results written to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
