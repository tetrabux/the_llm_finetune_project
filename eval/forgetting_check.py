import random
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = "checkpoints/qlora-run1"
N_QUESTIONS = 100
SEED = 42
N_BOOTSTRAP = 1000
LETTERS = ["A", "B", "C", "D"]


def load_mmlu_subset(n=N_QUESTIONS, seed=SEED):
    dataset = load_dataset("cais/mmlu", "all", split="test")
    dataset = dataset.shuffle(seed=seed).select(range(n))
    return dataset


def format_prompt(example):
    choices_text = "\n".join(f"{LETTERS[i]}. {choice}" for i, choice in enumerate(example["choices"]))
    user_content = f"{example['question']}\n{choices_text}\nAnswer with only the letter of the correct choice."
    return [
        {"role": "system", "content": "You are a helpful assistant answering multiple-choice questions."},
        {"role": "user", "content": user_content},
    ]


def generate_answer(model, tokenizer, example):
    messages = format_prompt(example)
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )["input_ids"].to(model.device)

    generation = model.generate(
        input_ids,
        max_new_tokens=5,
        do_sample=False,
    )
    raw = tokenizer.decode(generation[0][input_ids.shape[1]:], skip_special_tokens=True).strip().upper()
    for letter in LETTERS:
        if letter in raw:
            return letter
    return None


def bootstrap_ci(values, n_boot=N_BOOTSTRAP):
    bootstrapped_means = []
    for _ in range(n_boot):
        sample = random.choices(values, k=len(values))
        bootstrapped_means.append(sum(sample) / len(sample))
    bootstrapped_means.sort()
    lower = bootstrapped_means[int(n_boot * 0.025)]
    upper = bootstrapped_means[int(n_boot * 0.975)]
    return sum(values) / len(values), lower, upper


def score(predictions, references):
    correct = [1.0 if p == LETTERS[r] else 0.0 for p, r in zip(predictions, references)]
    mean, lower, upper = bootstrap_ci(correct)
    return {"accuracy_mean": mean, "accuracy_ci": (lower, upper), "n": len(correct)}


def evaluate_model(model, tokenizer, subset):
    predictions = [generate_answer(model, tokenizer, example) for example in tqdm(subset)]
    references = subset["answer"]
    return score(predictions, references)


def main():
    subset = load_mmlu_subset()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="cuda")
    base_results = evaluate_model(base_model, tokenizer, subset)
    del base_model
    torch.cuda.empty_cache()

    tuned_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="cuda")
    tuned_model = PeftModel.from_pretrained(tuned_model, ADAPTER_PATH)
    tuned_results = evaluate_model(tuned_model, tokenizer, subset)

    print("base:", base_results)
    print("tuned:", tuned_results)


if __name__ == "__main__":
    main()
