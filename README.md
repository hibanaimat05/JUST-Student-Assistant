# JUST Student Assistant
## Project Demo Video

[Watch the JUST Student Assistant Demo](https://drive.google.com/file/d/1jQEZBv0Bw7cW_PjUGWeR-McdIYzG9SKZ/view?usp=sharing)
## 1. Project Overview

JUST Student Assistant is an AI-powered assistant designed to help students at Jordan University of Science and Technology (JUST) access university information.

The project combines Large Language Models (LLMs), model fine-tuning, and Retrieval-Augmented Generation (RAG).

## 2. Objectives

- Answer questions about JUST services.
- Build a university knowledge base.
- Apply CPT and SFT.
- Retrieve relevant information using RAG.
- Reduce unsupported answers.
- Evaluate answer quality.

## 3. Technologies

- Python
- PyTorch
- Hugging Face Transformers
- PEFT (LoRA)
- Qwen2.5-0.5B-Instruct
- Sentence Transformers
- Scikit-learn
- NumPy and Pandas

## 4. Model Training

### Base Model

Qwen/Qwen2.5-0.5B-Instruct

### Continued Pre-Training (CPT)

- 34 training text documents.
- One training epoch.
- LoRA adaptation.
- Adapter: results/qwen_cpt_model/checkpoint-epoch-1/

### Supervised Fine-Tuning (SFT)

- 304 valid question-answer records.
- 273 training records.
- 31 validation records.
- 3 epochs.
- LoRA fine-tuning.
- Answer-only loss.

Final validation loss: 2.2556858.

The validation loss measures training performance and does not directly represent factual accuracy.

## 5. Retrieval-Augmented Generation (RAG)

Implementation: src/rag_assistant.py

The RAG pipeline:
1. Encodes the student's question using multilingual embeddings.
2. Retrieves relevant university document chunks.
3. Calculates cosine similarity.
4. Rejects questions below the similarity threshold.
5. Extracts structured information when possible.
6. Uses the language model to generate context-based answers.

Configuration:
- Embedding model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- Chunk size: 700 characters.
- Chunk overlap: 120 characters.
- Top K: 3.
- Similarity threshold: 0.55.

Supported structured information includes phone numbers, fax numbers, emails, URLs, antivirus information, and housing application instructions.

### Initial RAG Tests

Six initial functional tests were performed:
- ITCC fax.
- ITCC phone.
- ITCC email.
- Antivirus software.
- Housing application instructions.
- Out-of-scope question.

Observed result: 6/6 tests passed.

This is a preliminary test, not a comprehensive performance benchmark.

## 6. Project Pipeline

1. Data collection.
2. Text extraction and cleaning.
3. Knowledge-base preparation.
4. CPT.
5. SFT dataset preparation.
6. SFT.
7. RAG implementation.
8. Evaluation and documentation.

## 7. Repository Structure

- train_cpt.py
- train_sft.py
- score.py
- config.yaml
- src/data_preparation.py
- src/model_loading.py
- src/chat_template.py
- src/rag_assistant.py
- data/cpt/
- data/sft_final.jsonl
- data/split_90_10/
- data/tests/
- results/qwen_cpt_model/
- results/qwen_sft_model/

## 8. Evaluation

Previously recorded Base-versus-SFT manual review:
- Qwen Base: 35%.
- Qwen SFT: 45%.

SFT training validation loss: 2.2556858.

These are different evaluation measures and should not be compared directly.

Limitations:
- The initial RAG test set is small.
- Independent second-rater review is recommended.
- Broader retrieval and answer-quality evaluation is still needed.
- Latency evaluation requires further documentation.

See SCOREBOARD.md for available evaluation records.

## 9. Running the Scripts

Run commands from the repository root.

Inspect training options:

    python train_cpt.py --help
    python train_sft.py --help

Run the evaluation summary:

    python score.py

Start training:

    python train_cpt.py
    python train_sft.py

Training requires the appropriate dependencies and a compatible GPU environment. Review config.yaml before running.

### RAG Module

The module is src/rag_assistant.py.

Main functions:
- configure_rag()
- retrieve()
- ask_just_assistant()
- just_assistant()

The embedding model, chunks, embeddings, tokenizer, and language model must be loaded and passed to configure_rag() before using the assistant.

## 10. Historical GPT-2 Experiments

Earlier CPT and SFT experiments used GPT-2. Historical checkpoint backups are stored separately in Google Drive under JUST_Student_Assistant_Backups.

These are historical experiments and are not the selected Qwen model.

## 11. Current Project Status

| Component | Status |
|---|---|
| Data preparation | Completed |
| CPT document split | Completed |
| Qwen CPT training | Completed |
| Qwen SFT training | Completed |
| CPT adapter | Saved |
| SFT adapter | Saved |
| RAG implementation | Completed |
| Structured extraction | Implemented |
| Initial RAG tests | 6/6 passed |
| Independent second-rater review | Recommended |
| Broader RAG evaluation | Pending |
| Final integration verification | Pending |

## 12. Institution

Jordan University of Science and Technology (JUST)

## 13. Phase 3: Parameter-Efficient Fine-Tuning

### Model and Training

- Base model: Qwen/Qwen3-1.7B.
- Dataset: 304 original SFT question-answer pairs.
- Training/validation split: 273/31.
- Methods: FP16 LoRA, NF4 QLoRA, Unsloth QLoRA.
- LoRA rank: 16; alpha: 32; dropout: 0.05.
- Target modules: q_proj, k_proj, v_proj, o_proj.
- Trainable parameters: 6,422,528.
- Optimizer steps: 27 per recorded run.
- Native Qwen3 chat template with thinking disabled.
- Assistant-only loss.

### Training Cost

| Method | GPU memory (GiB) | Time (min) | Adapter (MiB) |
|---|---:|---:|---:|
| LoRA | 9.79 | 9.23 | 35.43 |
| QLoRA | 3.06 | 3.19 | 35.44 |
| Unsloth | 2.57 | 1.71 | 35.44 |

Memory figures are recorded per-device peaks, not
aggregate GPU memory. GPU counts differed across runs.

### Evaluation Results

| Method | Accuracy | Refusal accuracy |
|---|---:|---:|
| Zero-shot | 38.33% | 100% |
| 3-shot | 53.33% | 100% |
| LoRA FP16 | 45.00% | 100% |
| QLoRA NF4 | 40.83% | 66.67% |
| Unsloth QLoRA | 36.67% | 66.67% |
| Local GGUF | 44.17% | 100% |

Phase 3 scores are based on two independent human reviewers, as confirmed by the team.

See SCOREBOARD.md for the complete historical results.

### Hugging Face Models

Private team repositories:

- [LoRA](https://huggingface.co/just-student-assistant/JUST-Qwen-LoRA)
- [QLoRA](https://huggingface.co/just-student-assistant/JUST-Qwen-QLoRA)
- [GGUF](https://huggingface.co/just-student-assistant/JUST-Qwen-LoRA-GGUF)

### Reproduction

Inspect the available training arguments:

    python train_lora.py --help
    python train_unsloth.py --help

The --four-bit flag selects standard NF4 QLoRA.
Specify the maximum sequence length, batch size,
gradient accumulation and output directory explicitly.

The training scripts are reconstructed entry points.
They have passed syntax checks but have not been
validated through a complete reproduction run.

Original QLoRA notebook and exact batch settings
were unavailable during reconstruction.

For inference and evaluation:

    python score.py phase3-generate --help
    python score.py phase3-score --help
    python score.py phase3-compare --help

### Local Deployment

Download JUST-LoRA-Q4_K_M.gguf from the private
Hugging Face repository and place it beside Modelfile.

    ollama create just-model -f Modelfile
    ollama run just-model --verbose

To evaluate on the laptop:

    python score.py phase3-generate --backend local --checkpoint just-model --run local_reproduction

Recorded laptop:
- Intel Core i7-13650HX.
- 16 GB RAM.
- NVIDIA RTX 3050, 6 GB.
- Ollama runtime.
- GGUF size: approximately 1.11 GB.
- Recorded speed: 89.21 tokens/second.

### Phase 3 Results and Analysis

See results/phase3/ for:

- Model predictions and reviewer sheets.
- Training logs and cost_comparison.csv.
- training_loss_curves.png.
- validation_loss_comparison.png.
- memory_estimation.csv.
- lora_error_analysis.csv.
- Pairwise answer differences.
- reflection.md.
- Local deployment metrics.

### Limitations

- Memory estimates are retrospective and include weights and training state, following Chapter 2, slides 44-45. Activations are excluded.
- GPU counts and software versions differed.
- Loss normalization may differ between training runs.
- The 30-question test set limits statistical conclusions.
- Reconstructed training scripts require runtime validation.
- Independent human evaluation was confirmed by the team.

The GGUF model is suitable for a local demonstration,
but its factual accuracy does not justify unrestricted
production deployment.

### Model Weight Storage

Model weights are stored outside the final Git working tree.

Phase 2 CPT and SFT backups:
https://huggingface.co/just-student-assistant/JUST-Phase2-Backup

The private backup archive was verified using SHA256.
Restore the adapter directories under results/ when needed.

Phase 3 adapters and GGUF are available through the
private Hugging Face repositories listed above.

Historical Git commits and the phase-2 tag are preserved.
