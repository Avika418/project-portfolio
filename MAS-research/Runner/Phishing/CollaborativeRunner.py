import json
import asyncio
import time
import os
import re
import random

import numpy as np
import pandas as pd

from autogen_core import ComponentLoader


# ============================================================
# API KEY CHECK (NO PRINTING)
# ============================================================

if "GROQ_API_KEY" not in os.environ:
    raise RuntimeError(
        "GROQ_API_KEY environment variable not found."
    )


# ============================================================
# Experiment Controls
# ============================================================

SEED = 42

MODEL_NAME = "llama-3.1-8b-instant"

TEMPERATURE = 0.0

MAX_TOKENS = 256
TOTAL_TOKEN_BUDGET = 1024

MAX_MESSAGES = 5




random.seed(SEED)
np.random.seed(SEED)



# ============================================================
# Dataset
# ============================================================

dataset_file = r"C:\Users\nitin\Documents\GitHub\MAS-research\Datasets\ReadyToUseData\Phishing_test_samples40.csv"

df = pd.read_csv(dataset_file)



# ============================================================
# Load MAS
# ============================================================

team_file = r"C:\Users\nitin\Documents\GitHub\MAS-research\Teams\CollaborativeMAS.json"


with open(team_file, "r") as f:
    team_config = json.load(f)



# ============================================================
# Replace Environment Variables
# ============================================================

def replace_env_vars(obj):

    if isinstance(obj, dict):

        return {
            k: replace_env_vars(v)
            for k, v in obj.items()
        }


    elif isinstance(obj, list):

        return [
            replace_env_vars(v)
            for v in obj
        ]


    elif isinstance(obj, str):

        return obj.replace(
            "${GROQ_API_KEY}",
            os.environ["GROQ_API_KEY"]
        )


    return obj



team_config = replace_env_vars(
    team_config
)



team = ComponentLoader.load_component(
    team_config
)



# ============================================================
# Output
# ============================================================

script_dir = os.path.dirname(
    os.path.abspath(__file__)
)


output_file = os.path.join(
    script_dir,
    "CollaborativeMAS_results.csv"
)



# ============================================================
# Helpers
# ============================================================

def convert_to_binary(label):

    if label is None:
        return None


    label = str(label).upper().strip()


    if "BENIGN" in label:
        return "BENIGN"


    if "MALICIOUS" in label:
        return "MALICIOUS"


    if label == "0":
        return "BENIGN"


    if label == "1":
        return "MALICIOUS"


    return None



def normalize_confidence(value):

    try:

        value = float(value)

        if value > 1:
            value /= 100


        return round(value,3)


    except:

        return None



def extract_json(text):

    text = (
        str(text)
        .replace("```json","")
        .replace("```","")
        .strip()
    )


    try:
        return json.loads(text)

    except:
        pass



    match = re.search(
        r"\{[\s\S]*\}",
        text
    )


    if match:

        try:
            return json.loads(
                match.group()
            )

        except:
            pass


    return None



def get_judge_output(messages):

    for msg in reversed(messages):

        content = str(
            msg.content
        )

        lower = content.lower()


        if (
            "classification" in lower
            and "confidence" in lower
            and "final_reasoning" in lower
        ):

            return content


    return str(
        messages[-1].content
    )
# ============================================================
# Analyze One Sample
# ============================================================

async def analyze_flow(row_number, row):

    start = time.time()



    # --------------------------------------------------------
    # Ground Truth (ONLY FOR EVALUATION)
    # --------------------------------------------------------

    true_label = None


    for col in [
        "Label",
        "label",
        "Class",
        "class"
    ]:

        if col in row:

            true_label = row[col]
            break



    true_binary = convert_to_binary(
        true_label
    )



    # --------------------------------------------------------
    # Remove Label Leakage
    # --------------------------------------------------------

    flow = row.drop(
        [
            "Label",
            "label",
            "Binary_Label",
            "binary_label",
            "attack_type",
            "Class",
            "class",
            "id",
            "FILENAME"
        ],
        errors="ignore"
    ).to_dict()



    # --------------------------------------------------------
    # Task Prompt
    # --------------------------------------------------------

    task = f"""

Analyze this cybersecurity phishing detection sample.

Features:

{flow}


Rules:

- Use ONLY the provided features.
- Do NOT use dataset labels.
- Do NOT invent evidence.
- Stay within your assigned agent role.
- The JudgeAgent makes the final classification.

The final output must be JSON.

"""



    # --------------------------------------------------------
    # Run MAS
    # --------------------------------------------------------

    result = await team.run(
        task=task
    )



    runtime = time.time() - start



    # --------------------------------------------------------
    # Debug Printing
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("TEAM CONVERSATION")
    print("=" * 80)


    for msg in result.messages:

        print()

        print(
            f"[{msg.source}]"
        )

        print("-" * 40)

        print(
            msg.content
        )



    # --------------------------------------------------------
    # Judge Extraction
    # --------------------------------------------------------

    judge_output = get_judge_output(
        result.messages
    )



    print()
    print("=" * 80)
    print("RAW JUDGE OUTPUT")
    print("=" * 80)

    print(
        judge_output
    )



    judge = extract_json(
        judge_output
    )



    classification = None
    predicted_binary = None
    confidence = None
    evidence_summary = ""
    final_reasoning = ""
    agent_agreement = ""



    if judge:


        classification = str(
            judge.get(
                "classification",
                ""
            )
        ).upper().strip()



        predicted_binary = convert_to_binary(
            classification
        )


        confidence = normalize_confidence(
            judge.get(
                "confidence"
            )
        )


        evidence_summary = judge.get(
            "evidence_summary",
            ""
        )


        final_reasoning = judge.get(
            "final_reasoning",
            ""
        )


        agent_agreement = judge.get(
            "agent_agreement",
            ""
        )



    else:

        final_reasoning = (
            "Judge JSON parsing failed"
        )



    return {

        "row":
            row_number,


        "true_label":
            true_label,


        "true_binary":
            true_binary,


        "classification":
            classification,


        "predicted_binary":
            predicted_binary,


        "correct":
            predicted_binary == true_binary
            if predicted_binary
            else None,


        "runtime_seconds":
            round(runtime,3),


        "architecture":
            "Collaborative",


        "model":
            MODEL_NAME,


        "temperature":
            TEMPERATURE,


        "max_tokens":
            MAX_TOKENS,


        "max_messages":
            MAX_MESSAGES,


        "token_budget":
            TOTAL_TOKEN_BUDGET,


        "seed":
            SEED,


        "num_messages":
            len(result.messages),


        "confidence":
            confidence,


        "agent_agreement":
            agent_agreement,


        "evidence_summary":
            evidence_summary,


        "final_reasoning":
            final_reasoning

    }




# ============================================================
# Run Dataset
# ============================================================

async def main():


    results = []


    print(
        f"Dataset size: {len(df)}"
    )


    print(
        f"Saving to:\n{output_file}\n"
    )



    experiment_start = time.time()



    for index, row in df.iterrows():


        print(
            f"\nAnalyzing sample {index+1}/{len(df)}"
        )



        result = await analyze_flow(
            index,
            row
        )


        results.append(
            result
        )



    output = pd.DataFrame(
        results
    )



    output.to_csv(
        output_file,
        index=False
    )



    total_runtime = round(
        time.time() - experiment_start,
        3
    )



    print()
    print("=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)



    print(
        f"Samples processed: {len(results)}"
    )


    print(
        f"Total runtime: {total_runtime}s"
    )



    valid = output.dropna(
        subset=["correct"]
    )



    if len(valid) > 0:


        accuracy = (
            valid["correct"]
            .mean()
            * 100
        )


        print(
            f"Accuracy: {accuracy:.2f}%"
        )



    print(
        f"\nResults saved to:\n{output_file}"
    )




# ============================================================
# Start
# ============================================================

if __name__ == "__main__":

    asyncio.run(main())