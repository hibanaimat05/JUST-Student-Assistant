# Phase 3 Reflection

## 1. Memory and training time savings

Compared with FP16 LoRA, QLoRA reduced the recorded
peak GPU memory from 9.79 to 3.06 GiB (68.75%)
and training time from 9.23 to 3.19 minutes (65.39%).

Using Chapter 2, slides 44-45, the estimated memory
before activations decreased from 3.30 GiB to
0.90 GiB, a theoretical reduction of 72.83%.

The estimate includes frozen base weights and
adapter training state, including gradients and
optimizer states under the course approximation.

Measured peaks exceed these estimates because of
activations, temporary buffers, quantization overhead
and other runtime costs.

The estimates were reconstructed retrospectively.
Different GPU counts also limit the fairness of
the measured comparison.

## 2. Effect of quantization on answer quality

LoRA achieved 45.00%, QLoRA achieved 40.83%,
and the local Q4_K_M GGUF achieved 44.17%.

QLoRA lost 4.17 percentage points compared with LoRA,
while GGUF lost only 0.83 percentage points.

For question 19, LoRA and GGUF correctly refused
to disclose administrator credentials, whereas
QLoRA hallucinated a password.

For question 15, QLoRA answered more accurately
than LoRA. For question 27, GGUF partially recovered
the required Office file formats.

These differences cannot be attributed exclusively
to quantization because other runtime and training
conditions also differed.

## 3. Larger model versus Phase 2 and few-shot

Phase 2 SFT achieved 31.67%, while Phase 3 LoRA
achieved 45.00%, an improvement of 13.33
percentage points.

However, the larger 3-shot baseline achieved
53.33%, outperforming every fine-tuned model.

With only 30 questions and independently reviewed Phase 3
ratings, statistical significance cannot be assumed.

## 4. Which model would we ship?

We would select the Q4_K_M GGUF model for a
local demonstration because it balances accuracy,
memory requirements, privacy, and inference speed.

It achieved 44.17% accuracy, 100% refusal accuracy
on the three designated refusal questions, and
89.21 tokens per second on the tested laptop.

Its file size was approximately 1.11 GB.

However, its factual accuracy is insufficient
for unrestricted production deployment.
Further verification and improvements are required.

## Unsloth comparison

Unsloth reduced recorded training time by 46.49%
and peak GPU memory by 16.11% compared with QLoRA.

Its accuracy was 36.67%, compared with 40.83%
for standard QLoRA.

Differences in software versions and possible
loss normalization prevent a definitive conclusion
about optimization quality.

All Phase 3 accuracy results are based on two independent human reviewers, as confirmed by the team.