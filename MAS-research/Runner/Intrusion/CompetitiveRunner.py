"""Run the competitive MAS against the intrusion-detection test set."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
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
    get_judge_output,
    normalize_confidence,
    run_team_with_retry,
)


DEFAULT_TEAM = REPO_ROOT / "Teams" / "Intrusion" / "CompetitiveMAS.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "CompetitiveMAS_results.csv"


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

    flow = {
        str(column): clean_value(value)
        for column, value in row.items()
        if column not in leakage_columns
    }

    task = f"""
Analyze this network flow using a competitive cybersecurity multi-agent system.

Flow features:
{json.dumps(flow, indent=2, default=str)}

Agent responsibilities:
- Prosecutor Agent: present evidence supporting a MALICIOUS classification.
- Defense Agent: present evidence supporting a BENIGN classification.
- Skeptic Agent: critically evaluate both arguments and identify weak assumptions.
- Judge Agent: weigh all evidence and make the final classification.

Rules:
- Do not use the hidden label, attack_type, or any other ground-truth field.
- Do not convert missing values into zero.
- Do not infer an attack from one weak feature alone.
- For this CICFlowMeter dataset, a PortScan may appear as a very short, sparse flow with
  one forward and one backward packet, tiny repeated payloads, high rates caused by short
  duration, balanced directional rates, and PSH activity even when SYN and ACK are zero.
  Treat this as combined evidence only; no single feature is sufficient.
- Strong evidence may also support denial of service, brute force, botnet activity,
  infiltration, web attacks, or another clearly supported intrusion pattern.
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

    return {
        "dataset": dataset_name,
        "row": row_number,
        "true_label": true_label,
        "true_binary": true_binary,
        "classification": classification,
        "predicted_binary": predicted_binary,
        "correct": predicted_binary == true_binary if predicted_binary else None,
        "false_positive": true_binary == "BENIGN" and predicted_binary == "MALICIOUS",
        "false_negative": true_binary == "MALICIOUS" and predicted_binary == "BENIGN",
        "runtime_seconds": round(runtime, 3),
        "architecture": "Competitive",
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "max_messages": MAX_MESSAGES,
        "token_budget": TOTAL_TOKEN_BUDGET,
        "seed": SEED,
        "num_messages": len(messages),
        "message_characters": total_message_chars,
        "estimated_message_tokens": estimated_message_tokens,
        "confidence": normalize_confidence(judge.get("confidence")),
        "agent_agreement": judge.get("agent_agreement", ""),
        "evidence_summary": judge.get("key_evidence", judge.get("evidence_summary", "")),
        "final_reasoning": judge.get("final_reasoning", judge.get("reasoning", "")),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run the competitive intrusion-detection MAS.")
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

    print(f"Dataset size: {len(df)}")
    print(f"Saving to: {args.output}")

    for index, row in df.iterrows():
        print(f"\n[{index + 1}/{len(df)}] analyzing intrusion flow competitively")
        result = await analyze_flow(team, args.dataset.stem, int(index), row)
        append_result(args.output, result)
        print(
            f"Prediction: {result['classification']} | "
            f"truth: {result['true_binary']} | "
            f"correct: {result['correct']}"
        )

    print(f"\nExperiment complete. Results written to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
