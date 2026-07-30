import json
from transformers import AutoTokenizer
from datasets import Dataset

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
TRAIN_PATH = "data/processed/train.jsonl"
OUTPUT_PATH = "data/processed/train_formatted.jsonl"
SYSTEM_PROMPT = 'Extract structured information from the job posting into JSON matching this schema exactly: {"title": str, "company": str, "location": str, "remote": bool, "employment_type": "full-time|part-time|contract|internship", "salary_range": {"min": number|null, "max": number|null, "currency": str|null}, "required_skills": [str], "experience_level": "entry|mid|senior"}. Output only the JSON, no other text.'


def load_examples(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def build_messages(example):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["posting"]},
        {"role": "assistant", "content": json.dumps(example["extraction"])}
    ]


def format_example(tokenizer, messages):
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1],
        add_generation_prompt=True,
    )["input_ids"]
    full_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
    )["input_ids"]
    prompt_len = len(prompt_ids)
    labels = list(full_ids)
    labels[:prompt_len] = [-100] * prompt_len
    return full_ids, labels


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    examples = load_examples(TRAIN_PATH)
    formatted_examples = []
    for example in examples:
        messages = build_messages(example)
        input_ids, labels = format_example(tokenizer, messages)
        formatted_examples.append({"input_ids": input_ids, "labels": labels})
    dataset = Dataset.from_list(formatted_examples)
    dataset.to_json(OUTPUT_PATH)

if __name__ == "__main__":
    main()
