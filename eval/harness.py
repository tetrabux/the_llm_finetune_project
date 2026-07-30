import json
from transformers import AutoTokenizer
import random
from transformers import AutoModelForCausalLM
from tqdm import tqdm
from peft import PeftModel



TEST_PATH = "data/processed/test.jsonl"
SYSTEM_PROMPT = 'Extract structured information from the job posting into JSON matching this schema exactly: {"title": str, "company": str, "location": str, "remote": bool, "employment_type": "full-time|part-time|contract|internship", "salary_range": {"min": number|null, "max": number|null, "currency": str|null}, "required_skills": [str], "experience_level": "entry|mid|senior"}. Output only the JSON, no other text.'
N_BOOTSTRAP = 1000


def load_test_set(path):
    test_set = []
    with open(path, 'r') as f:
        for line in f:
            test_set.append(json.loads(line))
    return test_set

def generate(model, tokenizer, posting):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": posting},
    ]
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


def parse_json(raw_text):
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except:
        return None


def field_accuracy(prediction, reference):
    correct = 0
    total = len(reference)
    for key, value in reference.items():
        if key in prediction and prediction[key] == value:
            correct += 1
    return correct / total


def bootstrap_ci(values, n_boot=N_BOOTSTRAP):
    bootstrapped_means = []
    for _ in range(n_boot):
        sample = random.choices(values, k=len(values))
        bootstrapped_means.append(sum(sample) / len(sample))
    bootstrapped_means.sort()
    lower = bootstrapped_means[int(n_boot * 0.025)]
    upper = bootstrapped_means[int(n_boot * 0.975)]
    return sum(values) / len(values), lower, upper


def evaluate(model, tokenizer, test_set):
    json_valid_rates = []
    field_accuracies = []
    n=0
    for example in tqdm(test_set):
        raw_text = generate(model, tokenizer, example["posting"])
        parsed = parse_json(raw_text)
        if parsed:
            json_valid_rates.append(1.0)
            field_accuracies.append(field_accuracy(parsed, example["extraction"]))
        else:
            json_valid_rates.append(0.0)
            continue
        n+=1
    return {
        "json_valid_rate": sum(json_valid_rates) / len(json_valid_rates),
        "field_accuracy_mean": bootstrap_ci(field_accuracies)[0],
        "field_accuracy_ci": bootstrap_ci(field_accuracies)[1:],
        "n": n,
    }


def main():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", device_map="cuda")
    adapter_path = "checkpoints/qlora-run1"
    model = PeftModel.from_pretrained(model, adapter_path)
    test_set = load_test_set(TEST_PATH)
    results = evaluate(model, tokenizer, test_set)
    print(results)


if __name__ == "__main__":
    main()
