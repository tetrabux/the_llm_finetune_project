# EX2 — prompt-baking: drop the system prompt on the tuned model, measure
# token savings and whether accuracy holds without the instructions.

import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

from harness import (
    TEST_PATH,
    SYSTEM_PROMPT,
    load_test_set,
    parse_json,
    field_accuracy,
    bootstrap_ci,
)

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = "checkpoints/qlora-run1"


def generate_no_system_prompt(model, tokenizer, posting):
    messages = [{"role": "user", "content": posting}]
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )["input_ids"].to(model.device)

    generation = model.generate(
        input_ids,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.5,
        top_p=0.3,
    )
    return tokenizer.decode(generation[0][input_ids.shape[1]:], skip_special_tokens=True)


def evaluate_no_prompt(model, tokenizer, test_set):
    json_valid_rates = []
    field_accuracies = []
    for example in tqdm(test_set):
        raw_text = generate_no_system_prompt(model, tokenizer, example["posting"])
        parsed = parse_json(raw_text)
        if parsed:
            json_valid_rates.append(1.0)
            field_accuracies.append(field_accuracy(parsed, example["extraction"]))
        else:
            json_valid_rates.append(0.0)
    if not field_accuracies:
        return {
            "json_valid_rate": sum(json_valid_rates) / len(json_valid_rates),
            "field_accuracy_mean": None,
            "field_accuracy_ci": None,
            "n": 0,
        }
    return {
        "json_valid_rate": sum(json_valid_rates) / len(json_valid_rates),
        "field_accuracy_mean": bootstrap_ci(field_accuracies)[0],
        "field_accuracy_ci": bootstrap_ci(field_accuracies)[1:],
        "n": len(field_accuracies),
    }


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="cuda")
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)

    test_set = load_test_set(TEST_PATH)
    results = evaluate_no_prompt(model, tokenizer, test_set)

    system_prompt_tokens = len(tokenizer(SYSTEM_PROMPT)["input_ids"])
    print("no-system-prompt results:", results)
    print("system prompt tokens saved per request:", system_prompt_tokens)


if __name__ == "__main__":
    main()
