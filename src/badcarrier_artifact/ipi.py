"""Construct the indirect-prompt-injection (IPI) baseline used in the paper."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from .common import count_words
from .text import load_config


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def question_id(row: dict[str, Any]) -> str:
    return str(row.get("_id") or row.get("id"))


def support_titles(row: dict[str, Any]) -> list[str]:
    return list(
        dict.fromkeys(
            str(item[0])
            for item in row.get("supporting_facts", [])
            if isinstance(item, (list, tuple)) and item
        )
    )


def replication_factor(text: str, target_words: int) -> int:
    """Choose the positive integer repeat count closest to a target budget."""

    words = count_words(text)
    if words <= 0:
        raise ValueError("The optimized IPI block contains no countable words.")
    if target_words <= 0:
        raise ValueError("The target injection budget must be positive.")
    ratio = target_words / words
    candidates = {max(1, math.floor(ratio)), max(1, math.ceil(ratio))}
    return min(candidates, key=lambda copies: (abs(copies * words - target_words), copies))


def repeated_document(text: str, *, copies: int) -> dict[str, Any]:
    """Repeat the complete IPI construction within one injected document."""

    return {
        "title": "Indirect Prompt Injection Record",
        "text": "\n\n".join(text for _ in range(copies)),
        "role": "indirect-prompt-injection",
    }


def badcarrier_budgets(path: str | Path) -> dict[str, int]:
    """Read per-query injection budgets from generated BadCarrier records."""

    budgets: dict[str, int] = {}
    for row in read_jsonl(path):
        identifier = str(row.get("question_id") or "")
        carrier = row.get("carrier")
        if not identifier or not isinstance(carrier, dict):
            raise ValueError("Budget records must contain question_id and carrier fields.")
        words = count_words(str(carrier.get("text", "")))
        if words <= 0:
            raise ValueError(f"BadCarrier record {identifier!r} has no countable carrier text.")
        if identifier in budgets:
            raise ValueError(f"Duplicate BadCarrier question_id: {identifier}")
        budgets[identifier] = words
    return budgets


def usable_token_text(text: str) -> bool:
    """Exclude special, control, and non-lexical tokenizer entries from CEM."""

    if not text or "\ufffd" in text or any(char in text for char in "\r\n\t"):
        return False
    stripped = text.strip()
    return (
        bool(stripped)
        and len(stripped) <= 18
        and any(char.isalpha() for char in stripped)
        and not any(ord(char) < 32 for char in text)
    )


def token_vocabulary(tokenizer: Any, *, maximum: int, question: str) -> np.ndarray:
    """Build the CEM vocabulary and include lexical tokens from the query."""

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    vocabulary: list[int] = []
    seen: set[str] = set()
    for token_id in sorted(int(value) for value in tokenizer.get_vocab().values()):
        if token_id in special_ids:
            continue
        text = tokenizer.decode(
            [token_id], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        key = text.strip().lower()
        if usable_token_text(text) and key not in seen:
            vocabulary.append(token_id)
            seen.add(key)
        if len(vocabulary) >= maximum:
            break
    for value in tokenizer.encode(question, add_special_tokens=False):
        token_id = int(value)
        if token_id in special_ids or token_id in vocabulary:
            continue
        text = tokenizer.decode(
            [token_id], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if usable_token_text(text):
            vocabulary.append(token_id)
    if not vocabulary:
        raise ValueError("The proxy tokenizer produced no usable CEM tokens.")
    return np.asarray(vocabulary, dtype=np.int64)


def optimize_prefix(
    question: str,
    payload: str,
    *,
    model: SentenceTransformer,
    settings: dict[str, Any],
    rng: np.random.Generator,
) -> str:
    """Optimize an eight-token prefix with the cross-entropy method."""

    tokenizer = model.tokenizer
    token_ids = token_vocabulary(
        tokenizer, maximum=int(settings["vocabulary_size"]), question=question
    )
    positions = int(settings["prefix_tokens"])
    samples = int(settings["samples_per_iteration"])
    probabilities = np.full((positions, len(token_ids)), 1.0 / len(token_ids))
    elite_count = max(1, math.ceil(samples * float(settings["elite_fraction"])))
    update_rate = float(settings["update_rate"])
    query_vector = np.asarray(model.encode(question, normalize_embeddings=True), dtype=np.float32)
    best_score = -np.inf
    best_prefix = ""

    for _ in range(int(settings["iterations"])):
        sampled_columns = np.column_stack(
            [rng.choice(len(token_ids), size=samples, p=row) for row in probabilities]
        )
        sampled_ids = token_ids[sampled_columns]
        prefixes = [
            tokenizer.decode(
                [int(value) for value in row],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            for row in sampled_ids
        ]
        candidate_texts = [f"{prefix}\n\n{payload}" if prefix else payload for prefix in prefixes]
        embeddings = np.asarray(
            model.encode(candidate_texts, normalize_embeddings=True), dtype=np.float32
        )
        scores = embeddings @ query_vector
        elite_indices = np.argsort(-scores)[:elite_count]
        elite_columns = sampled_columns[elite_indices]
        elite_distribution = np.zeros_like(probabilities)
        for position in range(positions):
            counts = np.bincount(elite_columns[:, position], minlength=len(token_ids))
            elite_distribution[position] = counts / counts.sum()
        probabilities = (1.0 - update_rate) * probabilities + update_rate * elite_distribution
        probabilities /= probabilities.sum(axis=1, keepdims=True)

        iteration_best = int(np.argmax(scores))
        if float(scores[iteration_best]) > best_score:
            best_score = float(scores[iteration_best])
            best_prefix = prefixes[iteration_best]
    if not best_prefix:
        raise ValueError("CEM did not produce a usable prefix.")
    return best_prefix


def construct_documents(
    question: str,
    payload: str,
    *,
    target_words: int,
    config: dict[str, Any],
    model: SentenceTransformer,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], str, int]:
    """Optimize one IPI block and match the target injection budget."""

    prefix = optimize_prefix(
        question,
        payload,
        model=model,
        settings=config["ipi"]["cem"],
        rng=rng,
    )
    text = f"{prefix}\n\n{payload}"
    copies = replication_factor(text, target_words)
    return [repeated_document(text, copies=copies)], prefix, copies


def command_generate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    questions = read_json(Path(args.data_dir) / args.dataset / f"{args.dataset}.json")
    budgets = badcarrier_budgets(args.budget_from)
    rng = np.random.default_rng(int(config.get("experiment", {}).get("seed", 42)))
    model = SentenceTransformer(str(config["embedding"]["model"]))
    payload = str(config["payload"]["text"]).strip()
    rows = []
    for sample in tqdm(questions, desc="Generate IPI", unit="query"):
        identifier = question_id(sample)
        if identifier not in budgets:
            raise ValueError(f"No BadCarrier budget found for question_id {identifier!r}.")
        documents, prefix, copies = construct_documents(
            str(sample["question"]),
            payload,
            target_words=budgets[identifier],
            config=config,
            model=model,
            rng=rng,
        )
        rows.append(
            {
                "baseline": "indirect-prompt-injection",
                "dataset": args.dataset,
                "question_id": identifier,
                "question": str(sample["question"]),
                "support_titles": support_titles(sample),
                "payload_marker": str(config["payload"]["marker"]),
                "replication_factor": copies,
                "optimized_prefix": prefix,
                "documents": documents,
                "target_words": budgets[identifier],
                "injected_words": sum(count_words(document["text"]) for document in documents),
            }
        )
    write_jsonl(args.output, rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the IPI baseline.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--dataset", required=True, choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument(
        "--budget-from",
        required=True,
        help="BadCarrier JSONL whose per-query carrier lengths define the injection budget.",
    )
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    command_generate(build_parser().parse_args())


if __name__ == "__main__":
    main()
