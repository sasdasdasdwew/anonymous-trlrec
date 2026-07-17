"""Build provider-compatible LLM request files from training histories."""

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm


DATASETS = ("book-crossing", "dbbook2014", "ml1m")
MAX_HIS_NUM = 30


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare TRLRec LLM inputs.")
    parser.add_argument("--dataset", choices=DATASETS, default="book-crossing")
    parser.add_argument("--max-history", type=int, default=MAX_HIS_NUM)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="batch_input")
    return parser.parse_args()


def load_item_names(path):
    names = {}
    with path.open("r", encoding="utf-8") as file:
        next(file, None)
        for line in file:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split(" ", 2)
            if len(parts) != 3:
                continue
            try:
                item_id = int(parts[1])
            except ValueError:
                continue
            name = parts[2].replace("_", " ").strip()
            if name and name.lower() not in {"none", "nan"}:
                if name.startswith("http://") or name.startswith("https://"):
                    name = name.rsplit("/", 1)[-1].replace("_", " ")
                names[item_id] = name
    return names


def load_histories(path, item_names, max_history):
    histories = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            values = [int(value) for value in line.split()]
            if len(values) < 2:
                continue
            user_id = values[0]
            history = [item_names[item_id] for item_id in values[1:] if item_id in item_names]
            if history:
                histories[user_id] = history[-max_history:]
    return histories


def main():
    args = parse_args()
    dataset_dir = Path(args.data_root) / args.dataset
    item_names = load_item_names(dataset_dir / "item_list.txt")
    histories = load_histories(
        dataset_dir / "train.txt", item_names, args.max_history
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"{args.dataset}_user_max_his{args.max_history}_"
        "deepseek-chat_input.jsonl"
    )

    system_prompt = (
        "You are skilled at inferring user interests from preference history.\n"
        "You will receive a list of books or movies liked by an anonymous user.\n"
        "Infer up to five specific interests that best characterize this user "
        "by identifying recurring themes, genres, topics, and tones.\n"
        "Return only the interests, separated by commas.\n"
        "Do not include explanations or any extra text.\n"
        "Avoid overly generic interests such as fiction unless clearly dominant."
    )

    with output_path.open("w", encoding="utf-8") as file:
        for user_id, history in tqdm(histories.items(), desc="Preparing prompts"):
            payload = {
                "custom_id": str(user_id),
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "deepseek-chat",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": "[" + ", ".join(history) + "]"},
                    ],
                    "max_tokens": 1000,
                },
            }
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    print(f"Saved {len(histories)} prompts to {output_path}")


if __name__ == "__main__":
    main()
