
# Phase 3: Qwen3-1.7B LoRA Fine-Tuning

## 1. Project Overview

This phase focuses on fine-tuning the Qwen3-1.7B base language model
using Low-Rank Adaptation (LoRA) to improve its ability to answer
questions related to Jordan University of Science and Technology (JUST).

The goal is to build a university-specific assistant that provides
accurate and relevant answers based on the available JUST dataset.

## 2. Base Model

- Model: Qwen/Qwen3-1.7B
- Fine-tuning method: LoRA
- Precision: FP16
- Framework: PyTorch, Transformers and PEFT
- Hardware: Kaggle GPU environment

## 3. Dataset

The dataset contains 304 question-answer records.

| Dataset | Records |
|---|---:|
| Training | 273 |
| Validation | 31 |
| Evaluation test set | 30 |

The evaluation questions were kept separate from the training dataset.

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 3 |
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 |
| Per-device batch size | 1 |
| Gradient accumulation | 16 |
| Visible GPUs | 2 |
| Effective batch size | 32 |
| Learning rate | 2e-4 |
| Precision | FP16 |
| Optimizer steps | 27 |

The training used data parallelism across two visible GPUs.

## 5. Training Results

| Metric | Result |
|---|---:|
| Training Loss | 2.38749 |
| Validation Loss | 2.06650 |
| Training Time | 9.23 minutes |
| Peak GPU Memory | 9.79 GB |
| Completed Epochs | 3 |

## 6. Base vs. LoRA Evaluation

Both models were evaluated using the same 30-question test set.

| Metric | Qwen Base | Qwen LoRA |
|---|---:|---:|
| Fully Correct | 6 | 8 |
| Partially Correct | 9 | 13 |
| Incorrect | 15 | 9 |
| Hallucination | 13 | 8 |
| Weighted Score | 10.5 | 14.5 |
| Weighted Score Percentage | 35.00% | 48.33% |

Weighted score formula:

Weighted Score = Fully Correct + (0.5 × Partially Correct)

Weighted Score Percentage = (Weighted Score / Total Questions) × 100

The LoRA model improved the weighted score by 13.33 percentage
points compared with the base model.

## 7. Model Files

The trained LoRA adapter is available in:

models/qwen3-1.7b-lora-phase3/

Main files:

- adapter_model.safetensors
- adapter_config.json
- tokenizer.json
- tokenizer_config.json
- chat_template.jinja

## 8. How to Load the Fine-Tuned Model

Install the required libraries:

```bash
pip install torch transformers peft accelerate
```

Load the base model and LoRA adapter:

```python
import torch
from transformers import AutoTokenizer
from peft import AutoPeftModelForCausalLM

BASE_MODEL = "Qwen/Qwen3-1.7B"

ADAPTER_PATH = (
    "models/qwen3-1.7b-lora-phase3"
)

tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER_PATH
)

model = AutoPeftModelForCausalLM.from_pretrained(
    ADAPTER_PATH,
    torch_dtype=torch.float16,
    device_map="auto"
)

model.eval()

question = "What antivirus software does JUST provide?"

messages = [
    {"role": "user", "content": question}
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(model.device)

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False
    )

answer = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print(answer)
```

## 9. Evaluation Files

The evaluation and comparison files are stored in:

- data/tests/qwen_lora_30_predictions.csv
- data/tests/qwen_lora_30_evaluation_review.csv
- data/tests/base_vs_lora_comparison.csv
- results/model_results/qwen_base_vs_lora_phase3.csv
- results/model_results/phase3_base_vs_lora_final.csv

## 10. Limitations and Future Improvements

Although LoRA improved the weighted score, the evaluation score
remains limited.

Future improvements may include:

- Increasing the size and coverage of the JUST dataset.
- Improving answer completeness and factual accuracy.
- Reducing hallucinations.
- Reviewing difficult questions and incorrect predictions.
- Evaluating on a larger independent test set.
- Conducting independent human evaluation.

## 11. Conclusion

The Qwen3-1.7B model was successfully fine-tuned using LoRA
on JUST-specific question-answer data.

The weighted evaluation score increased from 35.00% for the
base model to 48.33% for the fine-tuned model.

This demonstrates an initial improvement in university-specific
question answering, while further optimization and evaluation
are still required.

---

Phase 3 - JUST Student Assistant Project
