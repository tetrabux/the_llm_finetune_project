import json
import os
import random
import time
import requests
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
OUTPUT_PATH = "data/raw/postings.jsonl"
NUM_EXAMPLES = 400

INDUSTRIES = [
    "software engineering", "data science", "marketing", "sales", "healthcare",
    "finance", "graphic design", "operations", "customer support", "legal",
    "human resources", "manufacturing", "education", "hospitality", "logistics",
    "cybersecurity", "product management", "biotech", "real estate", "retail",
]
SENIORITY = ["entry", "mid", "senior"]
EMPLOYMENT_TYPES = ["full-time", "part-time", "contract", "internship"]
REMOTE_OPTIONS = [True, False]
STYLES = [
    "as a clean, well-structured posting with bullet points",
    "as a messy wall of text with no clear sections",
    "with excessive corporate jargon and buzzwords",
    "written casually, like a startup Slack message",
    "with a table-like layout for requirements",
    "missing some details, written hastily",
    "very detailed and formal, like a corporate HR posting",
    "with emojis and informal tone",
]

SCHEMA_INSTRUCTIONS = """
{
  "title": "string",
  "company": "string",
  "location": "string",
  "remote": true or false,
  "employment_type": "full-time | part-time | contract | internship",
  "salary_range": {"min": number or null, "max": number or null, "currency": "string or null"},
  "required_skills": ["string"],
  "experience_level": "entry | mid | senior"
}
"""


def build_prompt():
    industry = random.choice(INDUSTRIES)
    seniority = random.choice(SENIORITY)
    employment_type = random.choice(EMPLOYMENT_TYPES)
    remote = random.choice(REMOTE_OPTIONS)
    style = random.choice(STYLES)

    return f"""Write a realistic job posting for a {seniority}-level {industry} role, {employment_type}, {"remote" if remote else "on-site or hybrid"}. Write it {style}.

Then extract the posting's information into JSON matching exactly this schema:
{SCHEMA_INSTRUCTIONS}

Respond with only a single JSON object, no markdown fences, no extra text, in this exact shape:
{{"posting": "<the full job posting text>", "extraction": <the JSON object per schema above>}}"""


def call_model(prompt):
    response = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {os.environ['OPEN_ROUTER_API_KEY']}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 1.0,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def parse_example(raw_text):
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    data = json.loads(text)
    assert "posting" in data and "extraction" in data
    return data


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    written = 0
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH) as f:
            written = sum(1 for _ in f)

    with open(OUTPUT_PATH, "a") as out:
        while written < NUM_EXAMPLES:
            prompt = build_prompt()
            try:
                raw = call_model(prompt)
                example = parse_example(raw)
            except Exception as e:
                print(f"skip: {e}")
                time.sleep(2)
                continue

            out.write(json.dumps(example) + "\n")
            out.flush()
            written += 1
            print(f"{written}/{NUM_EXAMPLES}")


if __name__ == "__main__":
    main()
