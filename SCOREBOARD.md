# JUST Student Assistant — SCOREBOARD

## 1. Project Evaluation Overview

The current evaluation includes three Qwen2.5-0.5B-Instruct variants:

- Base
- Continued Pre-Training (CPT)
- Supervised Fine-Tuning (SFT)

Evaluation dataset: 30 test questions per model.
Earlier CPT scores were provisional AI-assisted assessments.
A separate independent human evaluation of Base, CPT, and SFT
was subsequently completed; see Section 12.

Scoring system:
- 1.0 = Fully correct
- 0.5 = Partially correct
- 0.0 = Incorrect

The scores below are based on the existing manual review records.

## 2. Base vs. SFT Results

| Metric | Qwen Base | Qwen SFT |
|---|---:|---:|
| Total Questions | 30 | 30 |
| Weighted Score | 10.5 / 30 | 13.5 / 30 |
| Weighted Score (%) | 35% | 45% |
| Fully Correct | 6 | 7 |
| Partially Correct | 9 | 13 |
| Incorrect | 15 | 10 |
| Hallucinations | 13 | 8 |
| Incomplete Answers | 8 | 12 |
| Refusal Errors | 3 | 2 |
| Correct Refusals | 3 | 2 |

### Evaluation Observations

- Qwen SFT achieved a 10 percentage-point improvement
  over Qwen Base in weighted score.
- Fully correct answers increased from 6 to 7.
- Partially correct answers increased from 9 to 13.
- Incorrect answers decreased from 15 to 10.
- Recorded hallucinations decreased from 13 to 8.
- Refusal errors decreased from 3 to 2.

These observations describe the current reviewed test set.
They do not establish statistical significance or guarantee
performance on unseen questions.

### Evaluation Limitations

- The current review is not yet supported by a second
  independent human rater.
- Equivalent generation settings between Base and SFT
  must be verified before treating the comparison as final.
- The current evaluation summary script recalculates metrics
  from existing manually reviewed CSV files.
- It does not generate new model predictions.

## 3. GPT-2 CPT Training Results

The following results belong to the earlier GPT-2 CPT experiment.

| Metric | Result |
|---|---:|
| Model | GPT-2 |
| Training Stage | Continued Pre-Training |
| Training Documents | 34 |
| Sequence Length | 512 |
| Epochs | 1 |
| Training Steps | 28 |
| Initial Training Loss | 4.059410 |
| Final Training Loss | 2.594343 |
| Minimum Training Loss | 1.949719 |
| Average Training Loss | 2.975861 |
| Maximum Training Loss | 4.059410 |
| Loss Reduction | 1.465067 |

Notes:
- These metrics belong to GPT-2, not Qwen.
- The available loss records are training-loss records.
- Validation loss and CPT perplexity are not available
  in the currently recovered results.

## 4. Qwen CPT Evaluation

| Metric | Qwen CPT |
|---|---:|
| Total Questions | 30 |
| Weighted Score | 9 / 30 |
| Weighted Score (%) | 30% |
| Fully Correct | 4 |
| Partially Correct | 10 |
| Incorrect | 16 |

Evaluation notes:
- This section reports the earlier AI-assisted CPT evaluation.
- Its scores remain provisional and separate from the later
  independent human evaluation reported in Section 12.
- CPT results should not be treated as final human evaluation.
- The CPT manual review file contains the question-level scores.

## 5. Available Evaluation and Result Files

### Qwen Base Evaluation

- `results/model_results/qwen_base_30_predictions.csv`
- `results/model_results/qwen_base_30_evaluation_review.csv`
- `results/model_results/qwen_base_30_summary.csv`
- `results/model_results/qwen_base_summary_recalculated.csv`

### Qwen SFT Evaluation

- `data/tests/qwen_30_test_predictions_recovered.csv`
- `data/tests/qwen_30_evaluation_scored.csv`
- `results/model_results/qwen_30_evaluation_scored.csv`
- `results/model_results/qwen_sft_summary_recalculated.csv`

### Qwen CPT Evaluation

- `results/model_results/cpt_manual_review.csv`

### Three-Model Predictions and Review

- `results/model_results/phase2_three_model_predictions.csv`
- `results/model_results/phase2_three_model_review.csv`
- `results/model_results/phase2_human_evaluation.xlsx`

### Base vs. SFT Comparison

- `results/model_results/qwen_base_vs_sft_comparison.csv`
- `results/model_results/qwen_base_vs_sft_recalculated.csv`

### GPT-2 CPT Results

- `results/model_results/cpt_loss.csv`
- `results/model_results/gpt2_cpt_summary.csv`

## 6. Training and Evaluation Scripts

| Script | Purpose | Current Status |
|---|---|---|
| `train_cpt.py` | CPT training | Existing script; requires CUDA |
| `train_sft.py` | Qwen SFT with LoRA | Prepared and syntax-checked; new training run not performed |
| `score.py` | Calculate evaluation summaries | Tested on existing manual review files |

The evaluation script does not perform model inference,
latency measurement, or independent human scoring.

## 7. Pending Work

1. Verify that the three-model evaluation dataset is independent
   of all training and fine-tuning data.
2. Recover and verify Qwen CPT adapters and training logs,
   if available.
3. Review and validate the available inference latency results.
4. Complete any remaining validation analysis where supporting
   artifacts are available.
5. Verify the final repository contents and documentation.

The independent human evaluation of Base, CPT, and SFT has
been completed and is documented in Section 12.

## 8. Reporting Notes

- GPT-2 CPT results must not be presented as Qwen CPT results.
- Base and SFT scores are based on the current manual review.
- Recalculated CSV files contain summaries of existing scores;
  they are not a new model evaluation.
- Missing artifacts and pending evaluation requirements
  are explicitly identified rather than estimated.

---

This scoreboard reports the results and artifacts currently
available in the recovered project repository.


## 9. AI-Assisted Evaluation Suggestions (November 2026)

A separate question-level evaluation workbook was prepared
for the three Qwen2.5-0.5B-Instruct variants.

Evaluation dataset: 30 questions per model.

| Metric | Qwen Base | Qwen CPT | Qwen SFT |
|---|---:|---:|---:|
| Total Questions | 30 | 30 | 30 |
| AI-Assisted Suggested Score | 8 / 30 | 8.5 / 30 | 11.5 / 30 |
| Suggested Percentage | 26.67% | 28.33% | 38.33% |

Important notes:
- These scores are AI-assisted suggestions based on question-level
  comparisons with the reference answers.
- The project team has reviewed some of the suggested assessments.
- These scores are separate from the previously recorded evaluation
  results in Sections 2 and 4.
- They must not replace the existing manual-review results.
- Independent human verification and final score approval are pending.
- Reviewer 1, Reviewer 2, and Final Score fields remain unfilled
  in the suggestion workbook.

Workbook:
`results/model_results/phase2_human_evaluation_ALL_suggestions.xlsx`


## 10. Standardized Generation Settings

The three-model evaluation (Base, CPT, and SFT) used a shared
generation configuration in the evaluation notebook.

Generation settings:

| Parameter | Value |
|---|---|
| Base Model | Qwen/Qwen2.5-0.5B-Instruct |
| max_new_tokens | 150 |
| do_sample | False |
| pad_token_id | tokenizer.pad_token_id |
| eos_token_id | tokenizer.eos_token_id |
| Test Questions | 30 per model |
| Total Predictions | 90 |

Model variants:
- Base: Original pretrained model without an adapter.
- CPT: Base model with the CPT adapter.
- SFT: Base model with the SFT adapter.

All three variants were evaluated using the same
`model.generate()` parameters and the same test questions.

Scope limitation:

This verification applies to the three-model evaluation
that generated `phase2_three_model_predictions.csv`.
It does not independently establish the generation settings
used for earlier separate Base, SFT, or CPT evaluations.


## 11. Perplexity Evaluation Results

Perplexity evaluation was completed for the three Qwen2.5-0.5B-Instruct
model variants using 30 question-reference answer pairs.

### Evaluation Results

| Metric | Qwen Base | Qwen CPT | Qwen SFT |
|---|---:|---:|---:|
| Test Questions | 30 | 30 | 30 |
| Answer Tokens | 764 | 764 | 764 |
| Average NLL | 3.142745 | 3.031491 | 2.564734 |
| Perplexity | 23.167378 | 20.728115 | 12.997207 |

### Interpretation

- Qwen CPT achieved approximately 10.53% lower perplexity than Qwen Base.
- Qwen SFT achieved approximately 43.90% lower perplexity than Qwen Base.
- Qwen SFT achieved approximately 37.29% lower perplexity than Qwen CPT.

Qwen SFT obtained the lowest perplexity among the three evaluated models.

Lower perplexity indicates better prediction of the reference answer tokens
under the evaluation setup. It does not independently establish factual
correctness or overall response quality.

### Evaluation Method

- Base model: Qwen/Qwen2.5-0.5B-Instruct
- CPT: Base model with the CPT LoRA adapter.
- SFT: Base model with the SFT LoRA adapter.
- Evaluation examples: 30.
- Reference answer tokens: 764 per model.
- Only reference answer tokens were included in the loss calculation.
- The same questions and reference answers were used for all three models.

The independence of this evaluation dataset from all training and
fine-tuning data must be verified before describing it as an
independent held-out test set.

### Result File

- `results/model_results/phase2_perplexity_results.csv`

### Status

Perplexity calculation completed for Base, CPT, and SFT.


## 12. Independent Human Evaluation Results (November 2026)

An independent human evaluation was completed for the three
Qwen2.5-0.5B-Instruct model variants: Base, CPT, and SFT.

Evaluation setup:
- Test questions: 30 per model.
- Human reviewers: 2 independent reviewers.
- Total model answers evaluated: 90.
- Total individual ratings: 180.
- Scoring system:
  - 1.0 = Fully correct
  - 0.5 = Partially correct
  - 0.0 = Incorrect

### Human Evaluation Summary

| Metric | Qwen Base | Qwen CPT | Qwen SFT |
|---|---:|---:|---:|
| Reviewer 1 Average | 0.3333 | 0.3167 | 0.3667 |
| Reviewer 2 Average | 0.2667 | 0.2500 | 0.2667 |
| Final Average | 0.3000 | 0.2833 | 0.3167 |
| Final Average (%) | 30.00% | 28.33% | 31.67% |
| Fully Correct Ratings | 6 | 7 | 6 |
| Partially Correct Ratings | 24 | 20 | 26 |
| Incorrect Ratings | 30 | 33 | 28 |
| Exact Agreement | 80.00% | 80.00% | 80.00% |
| Weighted Cohen's Kappa | 0.7750 | 0.7931 | 0.7739 |

Note: Correct, partially correct, and incorrect counts represent
the 60 individual ratings per model (30 answers rated by two
reviewers), not unique questions.

### Interpretation

- Qwen SFT achieved the highest final average score (0.3167).
- Qwen Base achieved a final average score of 0.3000.
- Qwen CPT achieved a final average score of 0.2833.
- SFT showed a small improvement over Base in this human evaluation.
- CPT did not outperform Base according to the final average score.
- Exact agreement between the two reviewers was 80% for all models.
- Weighted Cohen's Kappa ranged from 0.7739 to 0.7931.

These results describe the evaluated set of 30 questions per model.
They do not establish statistical significance or guarantee
performance on unseen questions.

### Evaluation Method and Limitations

- Both reviewers evaluated the same 30 answers for each model.
- The final average combines the 60 individual ratings per model.
- Weighted Cohen's Kappa was calculated using ordinal categories:
  0 = Incorrect, 1 = Partially correct, and 2 = Fully correct.
- Blank error-type fields were retained where the corresponding
  score was 1.0; no error type was inferred or added.
- Human ratings assess answer quality against the supplied
  reference answers and evaluation rubric.
- The results should be interpreted alongside perplexity,
  latency, and other evaluation metrics.

### Human Evaluation Files

- `results/model_results/phase2_human_evaluation_reviewer1.xlsx`
- `results/model_results/phase2_human_evaluation_reviewer2.xlsx`
- `results/model_results/phase2_human_evaluation_summary.csv`
- `results/model_results/phase2_human_evaluation_summary.xlsx`

### Status

Independent human evaluation completed for Base, CPT, and SFT.
The summary files were generated from the two reviewers' ratings.


## 13. Combined Phase 2 and Phase 3 Scoreboard

The Phase 2 accuracy values below are copied from Section 12 (the completed
independent human evaluation), not from the earlier provisional/manual reviews.
No Phase 2 predictions or scores have been changed or re-scored. The Phase 3 model
ID and all new measurements will be filled in when verified.

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |
|---|---|---|---:|---:|---|---|
| 2 | Qwen2.5-0.5B-Instruct, base | No training | 30.00% | Not reported | — | — |
| 2 | Qwen2.5-0.5B-Instruct, CPT | Phase 2 CPT adapter | 28.33% | Not reported | Not recorded | Not recorded |
| 2 | Qwen2.5-0.5B-Instruct, SFT | Phase 2 SFT adapter | 31.67% | Not reported | Not recorded | Not recorded |
| 3 | Qwen/Qwen3-1.7B, Zero-shot | No training | 38.33% (provisional) | 100% | — | — |
| 3 | Qwen/Qwen3-1.7B, 3-shot | No training | 53.33% (provisional) | 100% | — | — |
| 3 | Qwen/Qwen3-1.7B + SFT | LoRA (16-bit base) | 45.00% (provisional) | 100% | 9.79 GB (reported) | 9.23 min |
| 3 | Qwen/Qwen3-1.7B + SFT | QLoRA (4-bit NF4 base) | 40.83% (provisional) | 66.67% | 3.06 GiB | 3.19 min |
| 3 | Qwen/Qwen3-1.7B + SFT | QLoRA with Unsloth | 36.67% (provisional) | 66.67% | 2.57 GiB | 1.71 min |
| 3 | Qwen/Qwen3-1.7B + LoRA (Q4_K_M GGUF) | Local deployment (Ollama) | 44.17% (provisional) | 100% | — | — |

### Shared evaluation protocol for Phase 3

- Use the same 30 test questions from Phase 2 without training on them.
- Use greedy decoding (`do_sample=False`, or temperature 0 for local inference)
  and a maximum of 150 new tokens per answer, matching the standardized Phase 2
  three-model evaluation in Section 10.
- Apply the selected larger instruct model's own chat template consistently.
- Use two independent human reviewers with the same 1 / 0.5 / 0 scoring rubric.
  Report their exact agreement and the mean score across all 30 questions.
- Record refusal accuracy consistently for the three designated refusal questions
  (17–19). The Phase 2 human-review refusal results are not available in this
  scoreboard; recover the originally recorded metric if available rather than
  treating an earlier SFT review as the final human evaluation.
- Use three non-test examples for the few-shot run, drawn from the training data.
- Use the same larger base model and revision for every Phase 3 run.

### Baseline provenance check

Section 5 lists `data/tests/qwen_30_test_predictions_recovered.csv` and
`data/tests/qwen_30_evaluation_scored.csv` under the Phase 2 Qwen SFT evaluation.
The earlier SFT review's 45% weighted score is not the Phase 3 zero-shot baseline.
The Phase 2 model (Qwen2.5-0.5B-Instruct) is smaller than the Phase 3 model required
by the assignment. Generate or recover a verified zero-shot and 3-shot evaluation
for the actual larger Phase 3 base model before filling those rows.

### Phase 3 status

- Base model: Qwen/Qwen3-1.7B
- Model precision: FP16
- GPU: NVIDIA Tesla T4 (Kaggle)
- Zero-shot and 3-shot baseline generation: Completed.
- Baseline review sheets: Completed.
- LoRA inference and review sheets: Completed.
- QLoRA standardized inference and review sheets: Completed.
- Unsloth training, inference and review sheets: Completed.
- Local deployment inference and review sheets: Completed (provisional).

### Phase 3 Evaluation Results

| Metric | Zero-shot | 3-shot | LoRA | QLoRA | Unsloth |
|---|---:|---:|---:|---:|---:|
| Test questions | 30 | 30 | 30 | 30 | 30 |
| Reviewer 1 accuracy | 40.00% | 56.67% | 50.00% | 46.67% | 43.33% |
| Reviewer 2 accuracy | 36.67% | 50.00% | 40.00% | 35.00% | 30.00% |
| Mean accuracy | 38.33% | 53.33% | 45.00% | 40.83% | 36.67% |
| Exact reviewer agreement | 73.33% | 80.00% | 80.00% | 76.67% | 73.33% |
| Refusal accuracy | 100% | 100% | 100% | 66.67% | 66.67% |
| Mean latency | 5.94 s | 5.49 s | 2.61 s | 3.34 s | 0.70 s |

### LoRA Training Results

- Training time: 9.23 minutes.
- Reported peak GPU memory: 9.79 GB.
- Epochs: 3.
- Training loss: 2.38749.
- Validation loss: 2.06650.

### QLoRA Training Results

- Training time: 3.19 minutes.
- Reported peak GPU memory: 3.06 GiB.
- Active GPUs: 1.
- Optimizer steps: 27.
- Training loss: 4.74685.
- Validation loss: 4.09821.

### Unsloth Training Results

- Training time: 1.71 minutes.
- Reported peak GPU memory: 2.57 GiB.
- Active GPUs: 1.
- Optimizer steps: 27.
- Training loss: 2.37414.
- Validation loss: 2.05736.
- Trainable parameters: 6,422,528.
- Adapter size: 35.44 MiB.

### Results Analysis

The 3-shot baseline achieved the highest overall accuracy (53.33%).

LoRA achieved the highest accuracy among the fine-tuned models (45.00%), followed by QLoRA (40.83%) and Unsloth (36.67%).

Unsloth reported approximately 46.5% shorter training time and 16.1% lower peak GPU memory than standard QLoRA, but its accuracy was 4.17 percentage points lower.

Training configurations and software environments differed, so resource comparisons should be interpreted with caution.

QLoRA and Unsloth correctly refused questions 17 and 18 but failed question 19.

LoRA is selected for local deployment based on the provisional evaluation results.

All six runs used the same 30 test questions and consistent decoding settings.

Scores use the 1 / 0.5 / 0 rubric.

Results are provisional until independent human reviewer provenance is confirmed.
### Local GGUF Deployment Results

- Model: Qwen3-1.7B + LoRA.
- Quantization: Q4_K_M.
- Runtime: Ollama 0.40.22.
- Hardware: Intel Core i7-13650HX, 16 GB RAM, NVIDIA RTX 3050 6 GB.
- GGUF file size: 1.11 GB.
- Test questions: 30.
- Reviewer 1 accuracy: 50.00%.
- Reviewer 2 accuracy: 38.33%.
- Mean weighted accuracy: 44.17% (provisional).
- Exact reviewer agreement: 76.67%.
- Refusal accuracy: 100%.
- Mean latency: 1.46 seconds.
- Generation speed: 89.21 tokens/second.
- GPU offload: 100%.

Compared with FP16 LoRA, the local GGUF model scored
0.83 percentage points lower. Seven answers were text-identical.

Results remain provisional until independent human
reviewer provenance is confirmed.

Model repository:
https://huggingface.co/just-student-assistant/JUST-Qwen-LoRA-GGUF

Adapter training revisions were not recorded. Available model revisions and evaluation settings are documented in the metadata.
