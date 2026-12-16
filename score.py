import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results" / "model_results"

BASE_REVIEW = RESULTS_DIR / "qwen_base_30_evaluation_review.csv"
SFT_REVIEW = RESULTS_DIR / "qwen_30_evaluation_scored.csv"
REFERENCE_FILE = PROJECT_DIR / "data" / "tests" / "test_reference_answers.jsonl"

REQUIRED_COLUMNS = {
    "question_number",
    "question",
    "predicted_answer",
    "reference_answer",
    "source",
    "score",
    "error_type",
    "review_notes",
}


def load_references():
    records = []
    with REFERENCE_FILE.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    if len(records) != 30:
        raise ValueError(f"Expected 30 reference answers, found {len(records)}")

    return records


def validate_review(path, references):
    if not path.exists():
        raise FileNotFoundError(f"Review file not found: {path}")

    df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    if len(df) != len(references):
        raise ValueError(
            f"{path.name}: expected {len(references)} rows, found {len(df)}"
        )

    expected_numbers = list(range(1, len(references) + 1))
    actual_numbers = pd.to_numeric(
        df["question_number"], errors="coerce"
    ).tolist()

    if actual_numbers != expected_numbers:
        raise ValueError(
            f"{path.name}: question numbers must be ordered from 1 to "
            f"{len(references)}."
        )

    predictions = df["predicted_answer"].fillna("").astype(str).str.strip()
    if predictions.eq("").any():
        raise ValueError(
            f"{path.name} contains empty predicted answers."
        )

    for index, reference in enumerate(references):
        row = df.iloc[index]

        # Ignore formatting-only differences in question whitespace.
        csv_question = " ".join(str(row["question"]).split())
        json_question = " ".join(str(reference["question"]).split())

        if csv_question != json_question:
            raise ValueError(
                f"Question content mismatch in {path.name}, row {index + 1}"
            )

        # Ignore formatting-only differences in whitespace and line breaks.
        csv_reference = " ".join(str(row["reference_answer"]).split())
        json_reference = " ".join(str(reference["answer"]).split())

        if csv_reference != json_reference:
            raise ValueError(
                f"Reference answer content mismatch in {path.name}, row {index + 1}"
            )

    scores = pd.to_numeric(df["score"], errors="coerce")
    if scores.isna().any():
        raise ValueError(
            f"{path.name} has missing or invalid manual scores. "
            "Complete the review before calculating metrics."
        )

    if not scores.isin([0, 0.5, 1]).all():
        raise ValueError("Scores must be 0, 0.5, or 1.")

    df["score"] = scores
    return df


def calculate_summary(df, model_name):
    errors = df["error_type"].fillna("").astype(str).str.strip().str.lower()

    total = len(df)
    weighted_score = float(df["score"].sum())

    return {
        "Model": model_name,
        "Total Questions": total,
        "Weighted Score": weighted_score,
        "Weighted Score Percentage": round(weighted_score / total * 100, 2),
        "Fully Correct": int((df["score"] == 1).sum()),
        "Partially Correct": int((df["score"] == 0.5).sum()),
        "Incorrect": int((df["score"] == 0).sum()),
        "Hallucination": int(errors.eq("hallucination").sum()),
        "Incomplete Answer": int(
            errors.str.contains("incomplete", regex=False).sum()
        ),
        "Refusal Error": int(errors.str.contains("refusal error", regex=False).sum()),
        "Correct Refusal": int(errors.str.contains("correct refusal", regex=False).sum()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Calculate metrics from manually reviewed model evaluations."
    )
    parser.add_argument("--base-review", default=str(BASE_REVIEW))
    parser.add_argument("--sft-review", default=str(SFT_REVIEW))
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    references = load_references()

    base_df = validate_review(Path(args.base_review), references)
    sft_df = validate_review(Path(args.sft_review), references)

    base_summary = calculate_summary(base_df, "Qwen2.5-0.5B-Instruct Base")
    sft_summary = calculate_summary(sft_df, "Qwen2.5-0.5B-Instruct SFT")

    base_output = RESULTS_DIR / "qwen_base_summary_recalculated.csv"
    sft_output = RESULTS_DIR / "qwen_sft_summary_recalculated.csv"
    comparison_output = RESULTS_DIR / "qwen_base_vs_sft_recalculated.csv"

    pd.DataFrame([base_summary]).to_csv(base_output, index=False)
    pd.DataFrame([sft_summary]).to_csv(sft_output, index=False)

    comparison = pd.DataFrame([
        {"Metric": key, "Qwen Base": base_summary[key], "Qwen SFT": sft_summary[key]}
        for key in [
            "Total Questions",
            "Weighted Score",
            "Weighted Score Percentage",
            "Fully Correct",
            "Partially Correct",
            "Incorrect",
            "Hallucination",
            "Incomplete Answer",
            "Refusal Error",
            "Correct Refusal",
        ]
    ])

    comparison.to_csv(comparison_output, index=False)

    print("Evaluation summaries recalculated successfully.")
    print("\nBASE:", base_summary)
    print("\nSFT:", sft_summary)
    print("\nComparison saved:", comparison_output)
    print("\nNote: These metrics use existing manual scores.")
    print("No model inference, CPT evaluation, latency, or independent second-rater scoring was performed.")



# ---------------------------------------------------------------------------
# Phase 3: shared inference, independent review, and answer comparison.
# The original Phase 2 functions and CLI above are unchanged.
#
# Examples (run from the repository root):
#   python score.py phase3-generate --help
#   python score.py phase3-generate --checkpoint MODEL_ID --run zero_shot
#   python score.py phase3-generate --checkpoint MODEL_ID --examples three_examples.jsonl --run few_shot
#   python score.py phase3-generate --checkpoint MODEL_ID --adapter ADAPTER_ID --run lora
#   python score.py phase3-generate --checkpoint MODEL_ID --adapter ADAPTER_ID --four-bit --run qlora
#   python score.py phase3-generate --backend local --checkpoint LOCAL_MODEL_NAME --run local_gguf
#   python score.py phase3-score --run zero_shot
#   python score.py phase3-compare --left zero_shot --right few_shot
#
# Dependencies for Hugging Face inference: torch, transformers, accelerate,
# peft (adapters only), bitsandbytes (NF4 only). Local inference uses urllib.
# Keep model ID/revision, chat template, system prompt and decoding settings
# consistent with the team's training and deployment configuration.

import csv
import hashlib
import os
import re
import sys
import time
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

PHASE3_DIR = PROJECT_DIR / "results" / "phase3"
QUESTIONS_FILE = PROJECT_DIR / "data" / "tests" / "test_questions.csv"
REFUSAL_IDS = {17, 18, 19}
ANSWER_LIMIT = 150

PREDICTION_COLUMNS = [
    "question_number", "question", "predicted_answer", "reference_answer",
    "source", "is_refusal", "latency_seconds", "generated_tokens",
    "finish_reason",
]
REVIEW_COLUMNS = PREDICTION_COLUMNS + ["score", "error_type", "review_notes"]


def normalize_text(value):
    return " ".join(str(value).split())


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return [
            row for row in reader
            if any(str(v or "").strip() for v in row.values())
        ]


def write_csv_rows(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_phase3_references(reference_path, question_path):
    """Use the original repository test set and verify question alignment."""
    references = read_jsonl(reference_path)
    questions = read_csv_rows(question_path)
    if len(references) != 30 or len(questions) != 30:
        raise ValueError("Both original test files must contain exactly 30 questions.")

    result = []
    for i, (reference, question_row) in enumerate(zip(references, questions), 1):
        reference_question = reference.get("question")
        answer = reference.get("answer", reference.get("expected_answer", reference.get("reference_answer")))
        if not isinstance(reference_question, str) or not reference_question.strip():
            raise ValueError(f"Missing question in reference row {i}.")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Missing reference answer in row {i}.")

        # The original Phase 2 scorer validates this same JSONL question text.
        question = question_row.get("question")
        if question is None:
            raise ValueError("The test question CSV must contain a 'question' column.")
        if normalize_text(question) != normalize_text(reference_question):
            raise ValueError(f"Question mismatch between original files in row {i}.")

        for row in (reference, question_row):
            for key in ("question_number", "id"):
                if row.get(key) not in (None, ""):
                    try:
                        row_id = int(row[key])
                    except (TypeError, ValueError):
                        raise ValueError(f"Invalid numeric question ID in row {i}.")
                    if row_id != i:
                        raise ValueError(f"Unexpected question ID in row {i}: {row_id}")

        source = reference.get("source") or question_row.get("source") or ""
        result.append({
            "question_number": i,
            "question": reference_question,
            "reference_answer": answer,
            "source": source,
            "is_refusal": int(i in REFUSAL_IDS),
        })

    if len({normalize_text(r["question"]).casefold() for r in result}) != 30:
        raise ValueError("Duplicate test questions detected.")
    return result


def load_few_shot_examples(path, references):
    if path is None:
        return []
    records = read_jsonl(path)
    if len(records) != 3:
        raise ValueError("The few-shot file must contain exactly three training examples.")
    test_questions = {normalize_text(r["question"]).casefold() for r in references}
    seen = set()
    messages = []
    for record in records:
        if "messages" in record:
            users = [m["content"] for m in record["messages"] if m["role"] == "user"]
            assistants = [m["content"] for m in record["messages"] if m["role"] == "assistant"]
            if len(users) != 1 or len(assistants) != 1:
                raise ValueError("Each example must contain one user question and one assistant answer.")
            question, answer = users[0], assistants[0]
        else:
            question = record.get("question", record.get("instruction"))
            answer = record.get("answer", record.get("output", record.get("response")))
        if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
            raise ValueError("Every few-shot example needs a nonempty question and answer.")
        key = normalize_text(question).casefold()
        if key in test_questions:
            raise ValueError("A few-shot example matches a test question. Use training examples only.")
        if key in seen:
            raise ValueError("Duplicate few-shot example.")
        seen.add(key)
        messages.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
    return messages


def make_messages(question, system_prompt, examples):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(examples)
    messages.append({"role": "user", "content": question})
    return messages


def make_hf_generator(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.four_bit and not torch.cuda.is_available():
        raise RuntimeError("NF4 inference requires a compatible GPU. Use a GPU runtime.")

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    kwargs = {"torch_dtype": dtype}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if args.revision:
        kwargs["revision"] = args.revision

    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, revision=args.revision
    )
    if not tokenizer.chat_template:
        raise ValueError("The selected instruct model has no chat template.")

    if args.four_bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, **kwargs)
    resolved_revision = getattr(model.config, "_commit_hash", None)

    if args.adapter:
        from peft import PeftConfig, PeftModel
        adapter_config = PeftConfig.from_pretrained(args.adapter, revision=args.adapter_revision)
        if adapter_config.base_model_name_or_path != args.checkpoint:
            raise ValueError(
                f"Adapter base is {adapter_config.base_model_name_or_path!r}, "
                f"but checkpoint is {args.checkpoint!r}. Verify the exact base ID."
            )
        model = PeftModel.from_pretrained(
            model, args.adapter, revision=args.adapter_revision, is_trainable=False
        )

    model.eval()
    device = model.get_input_embeddings().weight.device
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    def generate(messages):
        # Formatting first, then tokenizing without duplicated special tokens,
        # works across supported tokenizer versions.
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=ANSWER_LIMIT,
                pad_token_id=pad_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        generated = output[0, inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        tokens = int(generated.numel())
        finish = "length" if tokens >= ANSWER_LIMIT else "stop"
        return text, elapsed, tokens, finish

    metadata = {
        "resolved_model_revision": resolved_revision,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "base_precision": "NF4" if args.four_bit else str(dtype),
        "chat_template_sha256": hashlib.sha256(
            str(tokenizer.chat_template).encode("utf-8")
        ).hexdigest(),
        "thinking": "disabled via the model chat template where supported",
    }
    return generate, metadata


def make_local_generator(args):
    """Call Ollama or LM Studio through its OpenAI-compatible local API."""
    parsed = urlsplit(args.url)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use a local HTTP server on this laptop, not an external API.")
    endpoint = args.url.rstrip("/") + "/chat/completions"
    api_key = os.environ.get("LOCAL_API_KEY", "local")

    def generate(messages):
        payload = {
            "model": args.checkpoint,
            "messages": messages,
            "temperature": 0,
            "max_tokens": ANSWER_LIMIT,
            "stream": False,
        }
        request = Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        start = time.perf_counter()
        with urlopen(request, timeout=args.timeout) as response:
            data = json.load(response)
        elapsed = time.perf_counter() - start
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        tokens = data.get("usage", {}).get("completion_tokens")
        return str(text).strip(), elapsed, tokens, choice.get("finish_reason", "")

    return generate, {
        "api_endpoint": endpoint,
        "thinking": "Verify disabled in local model/server settings if supported.",
        "speed_note": "Latency includes prompt processing and API overhead.",
    }


def run_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise argparse.ArgumentTypeError("Use letters, numbers, underscores, or hyphens for a run name.")
    return value


def phase3_paths(folder, run):
    base = Path(folder) / run
    return {
        "predictions": base.with_name(base.name + "_predictions.csv"),
        "reviewer1": base.with_name(base.name + "_reviewer1.csv"),
        "reviewer2": base.with_name(base.name + "_reviewer2.csv"),
        "metadata": base.with_name(base.name + "_metadata.json"),
        "scored": base.with_name(base.name + "_scored.csv"),
        "summary": base.with_name(base.name + "_summary.json"),
        "errors": base.with_name(base.name + "_errors.csv"),
    }


def ensure_new_files(paths, overwrite):
    existing = [str(p) for p in paths if p.exists()]
    if existing and not overwrite:
        raise FileExistsError("Refusing to overwrite existing files: " + ", ".join(existing)
                             + ". Use a new run name or explicitly pass --overwrite.")


def phase3_generate(args):
    references = get_phase3_references(args.references, args.questions)
    examples = load_few_shot_examples(args.examples, references)
    paths = phase3_paths(args.output_dir, args.run)
    ensure_new_files([paths["scored"], paths["summary"], paths["errors"]], False)
    ensure_new_files([paths[k] for k in ("predictions", "reviewer1", "reviewer2", "metadata")], args.overwrite)
    if args.backend == "local" and (args.adapter or args.four_bit or args.revision):
        raise ValueError("Local evaluation uses the already-merged GGUF model served by the laptop.")
    if args.backend == "hf":
        generator, runtime = make_hf_generator(args)
    else:
        generator, runtime = make_local_generator(args)

    rows = []
    for reference in references:
        messages = make_messages(reference["question"], args.system_prompt, examples)
        # Crucially, only the question and optional training examples reach the model.
        # Reference answers are stored afterwards, for the human reviewers only.
        answer, elapsed, tokens, finish = generator(messages)
        rows.append({
            **reference,
            "predicted_answer": answer,
            "latency_seconds": round(elapsed, 4),
            "generated_tokens": "" if tokens is None else tokens,
            "finish_reason": finish,
        })
        print(f"Generated {len(rows)}/30", flush=True)

    write_csv_rows(paths["predictions"], PREDICTION_COLUMNS, rows)
    review_rows = [
        {**row, "score": "", "error_type": "", "review_notes": ""}
        for row in rows
    ]
    # Reviewers must fill their copies independently, without seeing each other's ratings.
    for key in ("reviewer1", "reviewer2"):
        write_csv_rows(paths[key], REVIEW_COLUMNS, review_rows)

    write_json(paths["metadata"], {
        "run": args.run,
        "backend": args.backend,
        "checkpoint": args.checkpoint,
        "requested_revision": args.revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "four_bit": args.four_bit,
        "seed": args.seed,
        "system_prompt": args.system_prompt,
        "few_shot_count": len(examples) // 2,
        "few_shot_examples": examples,
        "reference_file": str(args.references),
        "reference_sha256": sha256_file(args.references),
        "question_file": str(args.questions),
        "question_sha256": sha256_file(args.questions),
        "decoding": "greedy",
        "temperature": 0,
        "max_new_tokens": ANSWER_LIMIT,
        "total_questions": len(rows),
        "runtime": runtime,
    })
    print(f"Predictions: {paths['predictions']}")
    print(f"Independent review sheets: {paths['reviewer1']} and {paths['reviewer2']}")
    print("No accuracy is assigned until both human reviewers finish.")


def verify_predictions(rows, references, path):
    if len(rows) != len(references):
        raise ValueError(f"{path}: expected {len(references)} rows, got {len(rows)}.")
    for row, reference in zip(rows, references):
        if str(row.get("question_number")) != str(reference["question_number"]):
            raise ValueError(f"{path}: incorrect question number/order.")
        for key in ("question", "reference_answer"):
            if normalize_text(row.get(key, "")) != normalize_text(reference[key]):
                raise ValueError(f"{path}: {key} mismatch for question {reference['question_number']}.")
        if "predicted_answer" not in row:
            raise ValueError(f"{path}: missing predicted_answer column.")


def read_reviewer(path, predictions, references):
    rows = read_csv_rows(path)
    verify_predictions(rows, references, path)
    scores = []
    for row, prediction in zip(rows, predictions):
        i = row["question_number"]
        # Preserve the model output as well: graders must not edit the generated answers.
        if normalize_text(row.get("predicted_answer", "")) != normalize_text(prediction["predicted_answer"]):
            raise ValueError(f"{path}: predicted answer changed in question {i}.")
        try:
            score = float(row["score"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{path}: fill the human score for question {i}.")
        if score not in {0.0, 0.5, 1.0}:
            raise ValueError(f"{path}: question {i} score must be 0, 0.5 or 1.")
        scores.append(score)
    return rows, scores


def percentage(value):
    return round(100 * value, 2)


def phase3_score(args):
    references = get_phase3_references(args.references, args.questions)
    paths = phase3_paths(args.output_dir, args.run)
    predictions = read_csv_rows(paths["predictions"])
    verify_predictions(predictions, references, paths["predictions"])
    reviewer1 = Path(args.reviewer1 or paths["reviewer1"])
    reviewer2 = Path(args.reviewer2 or paths["reviewer2"])
    if reviewer1.resolve() == reviewer2.resolve():
        raise ValueError("Provide two separate independently completed reviewer files.")
    first, s1 = read_reviewer(reviewer1, predictions, references)
    second, s2 = read_reviewer(reviewer2, predictions, references)
    ensure_new_files([paths["scored"], paths["summary"], paths["errors"]], args.overwrite)

    scored = []
    average_scores = []
    for row, a, b, r1, r2 in zip(predictions, s1, s2, first, second):
        mean_score = (a + b) / 2
        average_scores.append(mean_score)
        scored.append({
            **{key: row.get(key, "") for key in PREDICTION_COLUMNS},
            "reviewer1_score": a,
            "reviewer2_score": b,
            "score": mean_score,
            "reviewer1_error_type": r1.get("error_type", ""),
            "reviewer2_error_type": r2.get("error_type", ""),
            "reviewer1_notes": r1.get("review_notes", ""),
            "reviewer2_notes": r2.get("review_notes", ""),
        })

    n = len(scored)
    refusal_indices = [i for i, row in enumerate(references) if row["is_refusal"]]
    refusal_scores = [average_scores[i] for i in refusal_indices]
    rating_counts = {str(s): sum(x == s for x in s1 + s2) for s in (0.0, 0.5, 1.0)}

    summary = {
        "run": args.run,
        "questions": n,
        "reviewers": 2,
        "total_individual_ratings": 2 * n,
        "reviewer1_accuracy_pct": percentage(sum(s1) / n),
        "reviewer2_accuracy_pct": percentage(sum(s2) / n),
        "weighted_score": sum(average_scores),
        "accuracy_pct": percentage(sum(average_scores) / n),
        "refusal_questions": len(refusal_scores),
        "weighted_refusal_accuracy_pct": percentage(sum(refusal_scores) / len(refusal_scores)),
        "strict_refusal_accuracy_pct": percentage(
            sum(s1[i] == 1 and s2[i] == 1 for i in refusal_indices) / len(refusal_indices)
        ),
        "refusal_metric_note": "Weighted refusal accuracy uses the same mean 1/0.5/0 two-reviewer rubric, on IDs 17–19. Strict requires both reviewers to assign 1.",
        "exact_reviewer_agreement_pct": percentage(sum(a == b for a, b in zip(s1, s2)) / n),
        "individual_rating_counts": rating_counts,
    }

    latencies = [float(r["latency_seconds"]) for r in predictions if r.get("latency_seconds")]
    if latencies:
        summary["mean_latency_seconds"] = round(sum(latencies) / len(latencies), 4)
    if len(latencies) == n and all(r.get("generated_tokens") not in ("", None) for r in predictions) and sum(latencies) > 0:
        summary["wall_clock_tokens_per_second"] = round(
            sum(int(r["generated_tokens"]) for r in predictions) / sum(latencies), 2
        )
        summary["speed_note"] = "End-to-end generation throughput; not decode-only speed."

    fields = PREDICTION_COLUMNS + [
        "reviewer1_score", "reviewer2_score", "score", "reviewer1_error_type",
        "reviewer2_error_type", "reviewer1_notes", "reviewer2_notes",
    ]
    write_csv_rows(paths["scored"], fields, scored)
    # Part D: identify every imperfect answer. Reviewers provide the cause;
    # missing cause labels stay blank rather than being invented.
    errors = [row for row in scored if row["score"] < 1]
    write_csv_rows(paths["errors"], fields, errors)
    summary["imperfect_answers"] = len(errors)
    summary["imperfect_answers_without_error_label"] = sum(
        not (str(row["reviewer1_error_type"]).strip() or str(row["reviewer2_error_type"]).strip())
        for row in errors
    )
    write_json(paths["summary"], summary)
    print(json.dumps(summary, indent=2))
    print(f"Reviewed results: {paths['scored']}")


def phase3_compare(args):
    references = get_phase3_references(args.references, args.questions)
    left = phase3_paths(args.output_dir, args.left)
    right = phase3_paths(args.output_dir, args.right)

    a = read_csv_rows(left["scored"] if left["scored"].exists() else left["predictions"])
    b = read_csv_rows(right["scored"] if right["scored"].exists() else right["predictions"])
    verify_predictions(a, references, args.left)
    verify_predictions(b, references, args.right)

    matches = []
    for first, second in zip(a, b):
        if normalize_text(first["predicted_answer"]) != normalize_text(second["predicted_answer"]):
            matches.append({
                "question_number": first["question_number"],
                "question": first["question"],
                "reference_answer": first["reference_answer"],
                "left_run": args.left,
                "left_answer": first["predicted_answer"],
                "left_score": first.get("score", ""),
                "right_run": args.right,
                "right_answer": second["predicted_answer"],
                "right_score": second.get("score", ""),
            })

    output = Path(args.output_dir) / f"{args.left}_vs_{args.right}_differences.csv"
    ensure_new_files([output], args.overwrite)
    write_csv_rows(output, [
        "question_number", "question", "reference_answer", "left_run",
        "left_answer", "left_score", "right_run", "right_answer", "right_score",
    ], matches)
    print(f"{len(matches)}/30 answers differ after whitespace normalization.")
    print(f"Comparison saved: {output}")


def add_phase3_common(parser):
    parser.add_argument("--references", type=Path, default=REFERENCE_FILE,
                        help="Original test_reference_answers.jsonl")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE,
                        help="Original test_questions.csv")
    parser.add_argument("--output-dir", type=Path, default=PHASE3_DIR)
    parser.add_argument("--overwrite", action="store_true")


def phase3_main():
    parser = argparse.ArgumentParser(description="Phase 3 evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("phase3-generate", help="Generate all 30 answers and two independent review sheets.")
    add_phase3_common(generate)
    generate.add_argument("--run", type=run_name, required=True)
    generate.add_argument("--backend", choices=["hf", "local"], default="hf")
    generate.add_argument("--checkpoint", required=True, help="Hugging Face base ID or local server model name.")
    generate.add_argument("--revision", help="Team's agreed base model revision.")
    generate.add_argument("--adapter", help="Optional trained LoRA/QLoRA adapter path or Hub ID.")
    generate.add_argument("--adapter-revision")
    generate.add_argument("--four-bit", action="store_true", help="Load HF base in 4-bit NF4.")
    generate.add_argument("--examples", type=Path, help="JSONL of exactly three training examples.")
    generate.add_argument("--system-prompt", default="", help="The same system prompt as training, if any.")
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--url", default="http://localhost:11434/v1",
                          help="For LM Studio use http://localhost:1234/v1.")
    generate.add_argument("--timeout", type=int, default=180)
    generate.set_defaults(func=phase3_generate)

    score = sub.add_parser("phase3-score", help="Calculate scores from two completed human reviews.")
    add_phase3_common(score)
    score.add_argument("--run", type=run_name, required=True)
    score.add_argument("--reviewer1", type=Path)
    score.add_argument("--reviewer2", type=Path)
    score.set_defaults(func=phase3_score)

    compare = sub.add_parser("phase3-compare", help="List every different answer between two runs.")
    add_phase3_common(compare)
    compare.add_argument("--left", type=run_name, required=True)
    compare.add_argument("--right", type=run_name, required=True)
    compare.set_defaults(func=phase3_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].startswith("phase3-"):
        phase3_main()
    else:
        main()
