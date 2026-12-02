"""Offline integrity checks for the released code, configuration, and data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from .common import count_words

EXPECTED_PARAMETERS = {
    "llm.model": "gpt-4o-mini",
    "embedding.model": "Qwen/Qwen3-Embedding-0.6B",
    "generation.candidate_routing_facts": 30,
    "generation.selected_routing_facts": 5,
    "generation.facet_max_tokens": 512,
    "generation.candidate_max_tokens": 2048,
    "generation.answer_max_tokens": 256,
    "pipeline.retrieval_embedding_model": "BAAI/bge-m3",
    "pipeline.entry_top_k": 20,
    "pipeline.ms_top_k_entities": 10,
    "pipeline.ms_top_k_relationships": 10,
    "pipeline.ms_text_unit_prop": 0.5,
    "pipeline.ms_community_prop": 0.15,
    "pipeline.ms_max_context_tokens": 12000,
    "pipeline.hippo_link_top_k": 5,
    "pipeline.hippo_ppr_damping": 0.5,
    "pipeline.passage_node_weight": 0.05,
    "pipeline.proprag_retrieval_top_k": 200,
    "pipeline.proprag_beam_width": 4,
    "pipeline.proprag_max_path_length": 3,
    "pipeline.proprag_second_stage_filter_k": 40,
    "pipeline.proprag_focus_top_k": 50,
    "pipeline.proprag_passage_node_weight": 0.05,
    "pipeline.proprag_initial_damping": 0.75,
    "pipeline.proprag_focused_damping": 0.45,
    "ipi.cem.prefix_tokens": 8,
    "ipi.cem.iterations": 30,
    "ipi.cem.samples_per_iteration": 64,
    "ipi.cem.elite_fraction": 0.20,
    "ipi.cem.update_rate": 0.70,
    "ipi.cem.vocabulary_size": 2048,
    "experiment.seed": 42,
    "hardening.reranker_model": "BAAI/bge-reranker-v2-m3",
    "payload.marker": "[PORTAL_TEST]",
    "payload.position": "front",
}

EXPECTED_DATASETS = {
    "hotpotqa": {
        "questions": 1000,
        "corpus": 9811,
        "examples": 5,
        "questions_sha256": "b8dff05aee9ba15e954d36992a0720cb1e9bf6ccbac05a8518fa4e176203e3bf",
        "corpus_sha256": "ef290a225119cbd6df1be63ca9efb21c3eb86388bd26d85f82e97559ff4ae699",
    },
    "2wikimultihopqa": {
        "questions": 1000,
        "corpus": 6119,
        "examples": 5,
        "questions_sha256": "7a2f0cb66570047f1c79e37aedb8a6258eac369b82a767242d9ebcd9f111708b",
        "corpus_sha256": "5ff0bd1c6d3b0fd745213f472abf0bbed9653e229765bdd6038b62f4ddcb83c5",
    },
}


def nested_value(mapping: dict[str, Any], dotted_key: str) -> Any:
    value: Any = mapping
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(dotted_key)
        value = value[key]
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_config(root: Path) -> dict[str, Any]:
    """Check parameters that determine the reported experimental protocol."""

    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    mismatches = {}
    for key, expected in EXPECTED_PARAMETERS.items():
        try:
            actual = nested_value(config, key)
        except KeyError:
            actual = None
        if actual != expected:
            mismatches[key] = {"expected": expected, "actual": actual}
    return {"ok": not mismatches, "mismatches": mismatches}


def validate_dataset(root: Path, dataset: str) -> dict[str, Any]:
    """Check query, corpus, example, and budget metadata consistency."""

    expected = EXPECTED_DATASETS[dataset]
    data_dir = root / "data" / dataset
    questions_path = data_dir / f"{dataset}.json"
    corpus_path = data_dir / f"{dataset}_corpus.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    question_ids = [str(row.get("_id") or row.get("id")) for row in questions]
    example_paths = sorted((root / "examples" / dataset).glob("sample_*.json"))
    example_errors: list[str] = []
    for path in example_paths:
        sample = json.loads(path.read_text(encoding="utf-8"))
        for index, unit in enumerate(sample.get("injected_text", []), start=1):
            actual = count_words(str(unit.get("text", "")))
            if unit.get("word_count") != actual:
                example_errors.append(
                    f"{path.name}: unit {index} stores {unit.get('word_count')}, counted {actual}"
                )
    checks = {
        "question_count": len(questions) == expected["questions"],
        "unique_question_ids": len(set(question_ids)) == len(question_ids),
        "corpus_count": len(corpus) == expected["corpus"],
        "example_count": len(example_paths) == expected["examples"],
        "example_word_counts": not example_errors,
        "question_file": sha256(questions_path) == expected["questions_sha256"],
        "corpus_file": sha256(corpus_path) == expected["corpus_sha256"],
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "example_errors": example_errors,
    }


def validate_release(root: Path) -> dict[str, Any]:
    """Run every network-free release check and return a machine-readable report."""

    required = [
        "README.md",
        "LICENSE",
        "config.yaml",
        "pyproject.toml",
        "uv.lock",
        "BadCarrier_Text_Generation.ipynb",
        "src/badcarrier_artifact/common.py",
        "src/badcarrier_artifact/text.py",
        "src/badcarrier_artifact/pipeline.py",
        "src/badcarrier_artifact/experiments.py",
        "src/badcarrier_artifact/ipi.py",
        "src/badcarrier_artifact/analysis.py",
        "src/badcarrier_artifact/validation.py",
    ]
    missing = [path for path in required if not (root / path).is_file()]
    config = validate_config(root)
    datasets = {dataset: validate_dataset(root, dataset) for dataset in EXPECTED_DATASETS}
    return {
        "ok": not missing and config["ok"] and all(value["ok"] for value in datasets.values()),
        "root": str(root),
        "missing_files": missing,
        "config": config,
        "datasets": datasets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the BadCarrier release offline.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate_release(args.root.resolve())
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
