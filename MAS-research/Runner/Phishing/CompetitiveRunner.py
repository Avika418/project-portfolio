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
# Experiment Controls
# ============================================================

SEED = 42

MODEL_NAME = "phi4-mini:latest"

TEMPERATURE = 0.0

MAX_TOKENS = 512

MAX_MESSAGES = 5

TOTAL_TOKEN_BUDGET = 2048


random.seed(SEED)
np.random.seed(SEED)



# ============================================================
# Dataset
# ============================================================

dataset_file = r"C:\Users\nitin\Documents\GitHub\MAS-research\Datasets\ReadyToUseData\Phishing_test_samples100 copy.csv"

df = pd.read_csv(dataset_file)



# ============================================================
# Load Competitive MAS
# ============================================================

team_file = r"C:\Users\nitin\Documents\GitHub\MAS-research\Teams\CompetitiveMAS.json"


with open(team_file, "r") as f:
    team_config = json.load(f)


team = ComponentLoader.load_component(team_config)



# ============================================================
# Output
# ============================================================

script_dir = os.path.dirname(
    os.path.abspath(__file__)
)


output_file = os.path.join(
    script_dir,
    "CompetitiveMAS_results.csv"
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


    return "NONE"



def normalize_confidence(value):

    try:

        value = float(value)

        if value > 1:
            value = value / 100

        return round(value,3)


    except:

        return None



def extract_json(text):

    if text is None:
        return None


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



    matches = re.findall(
        r"\{[\s\S]*?\}",
        text
    )


    for match in reversed(matches):

        try:

            data = json.loads(match)


            if "classification" in data:
                return data


        except:
            continue


    return None



def get_judge_output(messages):

    for msg in reversed(messages):

        content = str(msg.content)


        if (
            "classification" in content
            and
            "confidence" in content
            and
            "final_reasoning" in content
        ):

            return content


    return ""




# ============================================================
# Analyze One Sample
# ============================================================

async def analyze_flow(row_number,row):


    start = time.time()



    # ----------------------------
    # True Label
    # ----------------------------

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



    # ----------------------------
    # Remove Labels
    # ----------------------------

    flow = row.drop(
        [
            "Label",
            "label",
            "Binary_Label",
            "binary_label",
            "attack_type",
            "Class",
            "class"
        ],
        errors="ignore"
    ).to_dict()



    # ----------------------------
    # Prompt
    # ----------------------------

    task = f"""

Analyze this cybersecurity phishing detection sample.

Use ONLY the provided features.

Features:

{flow}


Classify the website as:

BENIGN

or

MALICIOUS


Agent workflow:

- ProsecutorAgent identifies malicious evidence.
- DefenseAgent identifies benign evidence.
- SkepticAgent evaluates evidence quality.
- JudgeAgent makes the final decision.


Rules:

- Use only provided features.
- Do not use dataset labels.
- Do not invent evidence.
- Strong phishing indicators outweigh weak website appearance features.
- Judge must return only JSON.


"""


    result = await team.run(
        task=task
    )



    runtime = time.time() - start



    # ----------------------------
    # Communication Characters
    # ----------------------------

    communication_chars = sum(
        len(str(msg.content))
        for msg in result.messages
    )



    # ----------------------------
    # Parse Judge
    # ----------------------------

    judge_output = get_judge_output(
        result.messages
    )


    judge = extract_json(
        judge_output
    )



    classification = None
    predicted_binary = None
    confidence = None
    evidence_summary = ""
    final_reasoning = ""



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


    



    else:

        final_reasoning = "Judge JSON parsing failed"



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
            "Competitive",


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



        "communication_chars":
            communication_chars,



        "confidence":
            confidence,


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


    for index,row in df.iterrows():


        print(
            f"Analyzing sample {index+1}/{len(df)}"
        )


        result = await analyze_flow(
            index,
            row
        )


        results.append(result)



    output = pd.DataFrame(
        results
    )


    output.to_csv(
        output_file,
        index=False
    )



    print("\nFinished!")
    print(
        f"Saved:\n{output_file}"
    )




# ============================================================
# Start
# ============================================================

if __name__ == "__main__":

    asyncio.run(main())