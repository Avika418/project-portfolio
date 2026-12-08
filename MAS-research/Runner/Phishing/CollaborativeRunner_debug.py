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



# ============================================================
# Important Features
# ============================================================

IMPORTANT_FEATURES = [

    "URL",
    "Domain",

    "URLLength",
    "DomainLength",
    "IsDomainIP",

    "TLD",

    "URLSimilarityIndex",
    "TLDLegitimateProb",
    "URLCharProb",

    "NoOfSubDomain",

    "HasObfuscation",
    "NoOfObfuscatedChar",

    "NoOfURLRedirect",

    "HasPasswordField",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasExternalFormSubmit",

    "Bank",
    "Pay",
    "Crypto",

    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",

    "NoOfiFrame",
    "NoOfExternalRef",

    "NoOfPopup",

    "IsHTTPS",

    # Resource features
    "LineOfCode",
    "LargestLineLength",
    "HasFavicon",
    "IsResponsive",
    "HasSocialNet",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef"
]



# ============================================================
# Dataset
# ============================================================

DATASET_NAME = "PhiUSIIL_Phishing"


dataset_file = (
r"C:\Users\nitin\Documents\GitHub\MAS-research"
r"\Datasets\ReadyToUseData\Phishing_test_samples100.csv"
)


df = pd.read_csv(dataset_file)



# ============================================================
# Load Collaborative MAS
# ============================================================

team_file = (
r"C:\Users\nitin\Documents\GitHub\MAS-research"
r"\Teams\CollaborativeMAS.json"
)


with open(team_file, "r", encoding="utf-8") as f:

    team_config = json.load(f)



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


# IMPORTANT:
# Do NOT delete old file.
# Results append after every sample.



# ============================================================
# Label Conversion
# ============================================================

def convert_to_binary(label):

    if label is None:
        return None


    label = str(label).upper().strip()


    if "BENIGN" in label:
        return "BENIGN"


    if "MALICIOUS" in label:
        return "MALICIOUS"


    if label == "1":
        return "MALICIOUS"


    if label == "0":
        return "BENIGN"


    if label == "-1":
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



# ============================================================
# JSON Extraction
# ============================================================

def extract_json(text):

    if text is None:
        return None


    text = str(text)


    text = (
        text
        .replace("```json","")
        .replace("```","")
        .strip()
    )



    try:

        return json.loads(text)


    except:

        pass



    matches = re.findall(
        r"\{[\s\S]*\}",
        text
    )



    for match in reversed(matches):

        try:

            return json.loads(match)


        except:

            continue



    return None



# ============================================================
# Judge Extraction
# ============================================================

def get_judge_output(messages):


    for msg in reversed(messages):

        content = str(msg.content)

        lower = content.lower()


        if (
            "classification" in lower
            and
            "confidence" in lower
        ):

            return content



    return None
# ============================================================
# Retry Wrapper
# ============================================================

async def run_team_with_retry(task):


    for attempt in range(MAX_RETRIES):

        try:

            return await team.run(
                task=task
            )


        except Exception as e:


            print()
            print("="*80)
            print("API ERROR")
            print("="*80)

            print(e)



            if attempt < MAX_RETRIES - 1:


                wait = min(
                    15 * (attempt + 1),
                    60
                )


                print(
                    f"Retrying in {wait}s..."
                )


                await asyncio.sleep(
                    wait
                )


            else:

                raise




# ============================================================
# Analyze Single Sample
# ============================================================

async def analyze_flow(row_number, row):


    start = time.time()



    # -------------------------
    # Ground Truth
    # -------------------------

    true_label = None


    if "Label" in row:

        true_label = row["Label"]


    elif "Result" in row:

        true_label = row["Result"]



    true_binary = convert_to_binary(
        true_label
    )



    # -------------------------
    # Remove Label Leakage
    # -------------------------

    clean_row = row.drop(

        [

            "FILENAME",
            "Label",
            "label",
            "Binary_Label",
            "binary_label",
            "attack_type",
            "Class",
            "class",
            "id",
            "Result",
            "malicious_score",
            "benign_score"

        ],

        errors="ignore"

    )



    # -------------------------
    # Feature Compression
    # -------------------------

    flow = {

        col: clean_row[col]

        for col in IMPORTANT_FEATURES

        if col in clean_row

    }



    if row_number == 0:

        print()
        print("="*80)
        print("SANITY CHECK")
        print("="*80)

        print(flow)




    # -------------------------
    # Task Prompt
    # -------------------------

    task = f"""

Analyze this website using a collaborative cybersecurity MAS.

Website features:

{flow}


Agent responsibilities:

Perceptual Agent:
- Extract objective cybersecurity observations.
- Do not classify.

Cognitive Agent:
- Analyze evidence.
- Determine which indicators increase or decrease risk.
- Do not make final decision.

Communicative Agent:
- Combine agent findings.
- Summarize evidence for the Judge.

Judge Agent:
- Provide final classification.

Rules:

- HTTPS provides zero security value.
- URL length alone is weak evidence.
- TLD alone is weak evidence.
- Normal websites must not be falsely classified.
- Strong indicators include:
    * credential harvesting
    * fake login pages
    * payment abuse
    * suspicious redirects
    * domain impersonation
    * obfuscation

Do not reveal chain-of-thought.

Return JSON only.

"""



    # -------------------------
    # Run MAS
    # -------------------------

    result = await run_team_with_retry(
        task
    )



    runtime = time.time() - start




    # -------------------------
    # Print Conversation
    # -------------------------

    print()
    print("="*80)
    print("TEAM CONVERSATION")
    print("="*80)



    for msg in result.messages:


        print(
            f"\n[{msg.source}]"
        )


        print(msg.content)



    # -------------------------
    # Communication Overhead
    # -------------------------

    num_messages = len(
        result.messages
    )


    total_message_chars = sum(

        len(str(msg.content))

        for msg in result.messages

    )


    estimated_message_tokens = (
        total_message_chars // 4
    )




    # -------------------------
    # Judge Parsing
    # -------------------------

    judge_output = get_judge_output(
        result.messages
    )


    print()
    print("="*80)
    print("RAW JUDGE OUTPUT")
    print("="*80)

    print(judge_output)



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

            "key_evidence",

            judge.get(
                "evidence_summary",
                ""
            )

        )



        final_reasoning = judge.get(

            "final_reasoning",

            judge.get(
                "reasoning",
                ""
            )

        )



        agent_agreement = judge.get(

            "agent_agreement",
            ""

        )




    # -------------------------
    # Error Metrics
    # -------------------------

    false_positive = (

        true_binary == "BENIGN"

        and

        predicted_binary == "MALICIOUS"

    )


    false_negative = (

        true_binary == "MALICIOUS"

        and

        predicted_binary == "BENIGN"

    )




    # -------------------------
    # Return Results
    # -------------------------

    return {


        "dataset":

            DATASET_NAME,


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



        "false_positive":

            false_positive,


        "false_negative":

            false_negative,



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

            num_messages,



        "message_characters":

            total_message_chars,



        "estimated_message_tokens":

            estimated_message_tokens,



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
# Append Result
# ============================================================

def save_result(result):


    df_out = pd.DataFrame(
        [result]
    )


    if os.path.exists(output_file):


        df_out.to_csv(

            output_file,

            mode="a",

            header=False,

            index=False

        )


    else:


        df_out.to_csv(

            output_file,

            index=False

        )





# ============================================================
# Main
# ============================================================

async def main():


    print(
        f"Dataset size: {len(df)}"
    )


    print(
        f"Saving to:\n{output_file}"
    )



    for index,row in df.iterrows():


        print()

        print(
            f"Analyzing sample {index+1}/{len(df)}"
        )



        try:


            result = await analyze_flow(

                index,

                row

            )



        except Exception as e:


            print(
                "FAILED:",
                e
            )


            result = {


                "dataset":
                    DATASET_NAME,


                "row":
                    index,


                "classification":
                    None,


                "correct":
                    None,


                "final_reasoning":
                    str(e)

            }




        # Save after EVERY sample

        save_result(
            result
        )




        # Rate limit cooldown

        if index < len(df)-1:


            delay = min(

                MIN_DELAY + index*2,

                MAX_DELAY

            )


            print(
                f"Cooldown: {delay}s"
            )


            await asyncio.sleep(
                delay
            )



    print()
    print("="*80)
    print("EXPERIMENT COMPLETE")
    print("="*80)


    print(
        output_file
    )





# ============================================================
# Run
# ============================================================

if __name__ == "__main__":

    asyncio.run(main())