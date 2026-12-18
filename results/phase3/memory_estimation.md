# Memory Estimation

Based on Chapter 2, slides 44-45.

Base parameters: 1,720,574,976.
Trainable adapter parameters: 6,422,528.

Full fine-tuning:
N x (2 + 14) bytes.

LoRA:
N x 2 + A x 16 bytes.

QLoRA and Unsloth:
N x 0.5 + A x 16 bytes.

These are approximate memory estimates before
activations and additional quantization overhead.

Full fine-tuning exceeds the nominal 16 GB T4
memory capacity even before activations.

LoRA and QLoRA fit within the theoretical budget,
with QLoRA providing more memory headroom.

Measured peaks include additional runtime costs.
LoRA used two GPUs, while QLoRA and Unsloth
used one GPU. Recorded peaks are per-device,
not aggregate memory measurements.

These estimates were reconstructed retrospectively
using the course slides, not recorded before training.
Full fine-tuning was estimated only, not performed.
