import os
import json
import openai

def load_client_summary(client_id):
    base_path = f"client_xai_outputs/{client_id}"

    summary = {}

    try:
        with open(os.path.join(base_path, "classification_report.json")) as f:
            report = json.load(f)
            summary["accuracy"] = report["accuracy"]
            summary["precision_abnormal"] = report["Abnormal"]["precision"]
            summary["recall_abnormal"] = report["Abnormal"]["recall"]
            summary["f1_abnormal"] = report["Abnormal"]["f1-score"]
    except FileNotFoundError:
        summary["error"] = "Missing classification report."

    try:
        with open(os.path.join(base_path, "top_contributing_features.json")) as f:
            top_feats = json.load(f)
            summary["top_features"] = top_feats[:5]  # top 5 only
    except FileNotFoundError:
        summary["top_features"] = "Not found."

    return summary  

def build_prompt_from_summary(summary, client_id):
    if "error" in summary:
        return f"Client {client_id}'s data is incomplete. Please re-run the evaluation."
    prompt = f"""You are an industrial anomaly analysis assistant.
Below are results from client {client_id}:

🔹 **Evaluation Metrics**
- Accuracy: {summary['accuracy']:.2f}
- Precision (Abnormal): {summary['precision_abnormal']:.2f}
- Recall (Abnormal): {summary['recall_abnormal']:.2f}
- F1-score (Abnormal): {summary['f1_abnormal']:.2f}

🔸 **Top Contributing MFCC Features (from SHAP + PCA):**
"""

    for i, feat in enumerate(summary["top_features"]):
        prompt += f"- Feature {i+1}: MFCC_{feat['mapped_mfcc']} at Frame {feat['frame']}\n"

    prompt += """
Based on these, explain:
1. What MFCC patterns suggest possible failure?
2. What actions might an engineer take based on this?

Keep the tone technical but readable.
"""
    return prompt

import requests

def call_llm(prompt, model="mistralai/mixtral-8x7b-instruct", api_key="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"):
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://your-project-url.com",  # can be anything
        "X-Title": "TwinSense-Test",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant for audio anomaly analysis."},
            {"role": "user", "content": prompt}
        ]
    }

    response = requests.post(url, headers=headers, json=payload)
    return response.json()['choices'][0]['message']['content']


def analyze_client(client_id):
    summary = load_client_summary(client_id)
    prompt = build_prompt_from_summary(summary, client_id)
    response = call_llm(prompt)
    print("\n🔍 LLM Response:")
    print(response)

if __name__ == "__main__":
    analyze_client("client1")