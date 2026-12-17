# Phase 3 — Local LoRA GGUF deployment

## Model selection and conversion

The Qwen3-1.7B FP16 LoRA adapter was chosen over Part A QLoRA using the supplied provisional scores (45.00% vs. 40.83%). The 3-shot baseline achieved 53.33%, but was not a Part A trained model.

- Base: `Qwen/Qwen3-1.7B`, requested revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Adapter: `models/qwen3-1.7b-lora-phase3`.
- Original merge: FP16 base, PEFT `merge_and_unload(safe_merge=True)`, with the adapter's tokenizer. Three held-out sample answers before/after merge matched exactly.
- Original conversion: llama.cpp `b12842`, converted to F16 GGUF and then quantized to Q4_K_M with `llama-quantize`.
- GGUF: [team private Hugging Face repository](https://huggingface.co/just-student-assistant/JUST-Qwen-LoRA-GGUF).
- File size: 1,107,408,736 bytes. SHA-256: `c8e5c909eb4f10c971209870efcb0efb27a3d13d4b3d504552751ceb07e5652e`.

To reproduce the merge/conversion, prepare the original FP16 CUDA environment and the llama.cpp b12842 converter and quantizer. From the repository root:

```bash
python merge_and_convert.py --llama-cpp /path/to/llama.cpp --quantizer /path/to/llama-quantize
```

This script reconstructs the executed notebook steps; its syntax was checked separately, not rerun end-to-end. The actual merge check and conversion evidence are in `results/phase3/local_merge_check.json` and `results/phase3/local_metadata.json`.

## Run locally

Download `JUST-LoRA-Q4_K_M.gguf` from the private model repository and place it next to the Modelfile and `local_eval.py` (do not commit the GGUF). With Ollama installed and running:

```text
ollama create just-lora -f Modelfile
python local_eval.py
```

The original import used a minimal Modelfile containing the FROM line. The supplied Modelfile additionally defines the single-turn non-thinking Qwen3 format and generation defaults; it was not separately executed. The actual standardized local inference script used raw Ollama /api/generate requests (not a cloud endpoint), verified the one-user Qwen3 template against the merged tokenizer, and explicitly set temperature 0, seed 42, max 150 tokens, stop markers and no thinking. It reuses the exact 30 question/reference records from the supplied standardized LoRA CSV; only questions are sent to the local inference API. Run the script in a fresh directory with the GGUF, and move existing results before rerunning.

The local script saves predictions, blank independent-review sheets, FP16 comparison, timing metadata and a ZIP. The two supplied ratings were collected separately and combined under the same 1 / 0.5 / 0 rubric; their independent human provenance is not verified.

## Observed results

- Windows laptop: Intel Core i7-13650HX, 16 GB RAM, NVIDIA RTX 3050 6 GB.
- Ollama 0.40.22; reported 100% GPU offload; 2,048 context tokens during evaluation.
- Aggregate generation: 89.21 tokens/s; mean per-question latency: 1.46 s.
- Mean weighted accuracy: 44.17% provisional; reviewer 1: 50.00%, reviewer 2: 38.33%; agreement: 76.67%; refusal accuracy: 100%.
- LoRA FP16: 45.00%; local GGUF: 44.17% (-0.83 percentage points); seven exact text matches, 23 text changes. Mean review score improved on 3 questions, decreased on 4, unchanged on 23. Inference backend and quantization both differ, so the changes cannot be attributed to quantization alone.
- Three local generations hit the 150-token limit (questions 11, 27, 30).

Detailed evidence and per-question comparisons: `results/phase3/local_review_summary.json`, `local_metadata.json`, `local_comparison.csv`, and `phase3_pairwise_analysis.csv` in the same results directory. See SCOREBOARD for all model comparisons.
