"""Reproduction of the Phase 3 LoRA merge and llama.cpp Q4_K_M conversion.

Run from the project root in a CUDA-enabled FP16 environment (e.g., Kaggle T4).
Requires torch, transformers, peft, accelerate, and a compatible llama.cpp converter.
Use llama.cpp b12842 and its llama-quantize binary, as in the recorded run.
No Hugging Face write token is needed to convert. Do not commit weights or tokens.
"""
import argparse
import csv
import hashlib
import json
import os
import pathlib
import subprocess
import sys

BASE = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="models/qwen3-1.7b-lora-phase3")
    parser.add_argument("--predictions", default="results/phase3/lora_predictions.csv")
    parser.add_argument("--llama-cpp", required=True, type=pathlib.Path)
    parser.add_argument("--quantizer", required=True, type=pathlib.Path)
    parser.add_argument("--output-dir", default="phase3_conversion", type=pathlib.Path)
    args = parser.parse_args()
    converter = args.llama_cpp.resolve() / "convert_hf_to_gguf.py"
    quantizer = args.quantizer.resolve()
    if not converter.is_file() or not quantizer.is_file():
        parser.error("Invalid converter or quantizer path.")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory already contains files. Use a fresh directory.")
    output.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("This reproduction requires a CUDA GPU for FP16 inference.")
    torch.manual_seed(42)
    with open(args.predictions, encoding="utf-8-sig", newline="") as f:
        questions = {int(r["question_number"]): r["question"] for r in csv.DictReader(f)}
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, torch_dtype=torch.float16, device_map={"": 0}
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    def answer(active, question):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        with torch.inference_mode():
            generated = active.generate(**inputs, do_sample=False, max_new_tokens=150)
        return tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    selected = [questions[i] for i in (1, 17, 30)]
    before = [answer(model, question) for question in selected]
    merged = model.merge_and_unload(safe_merge=True)
    merged.eval()
    after = [answer(merged, question) for question in selected]
    checks = [{"question": question, "before": b, "after": a, "match": b == a}
              for question, b, a in zip(selected, before, after)]
    (output / "local_merge_check.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    if not all(row["match"] for row in checks):
        raise RuntimeError("Merge smoke-check differs; inspect results before converting.")
    merged_dir = output / "merged"
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    f16 = output / "JUST-LoRA-F16.gguf"
    q4 = output / "JUST-LoRA-Q4_K_M.gguf"
    subprocess.run([sys.executable, str(converter), str(merged_dir),
                    "--outfile", str(f16), "--outtype", "f16"], check=True)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(quantizer.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    subprocess.run([str(quantizer), str(f16), str(q4), "Q4_K_M"], env=env, check=True)
    with q4.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(f"GGUF CONVERSION COMPLETED: {q4.name}, {q4.stat().st_size} bytes, SHA256={digest}")

if __name__ == "__main__":
    main()
