# Qwen3-ASR-VI Configuration Guide

## 1. Overview
The Qwen3-ASR-VI system is configured primarily through Python package dependencies (`pyproject.toml`), command-line arguments for operational scripts, and hardware-specific PyTorch configurations.

## 2. Hardware Requirements & Precision

Speech recognition models, especially those based on LLM architectures (like Qwen), are highly sensitive to hardware configurations.

### 2.1 GPU Memory (VRAM)
*   **Base Model (0.6B):** Requires approximately 2-4GB of VRAM for inference at FP16/BF16.
*   **Fine-tuning (LoRA):** Requires approximately 8-12GB of VRAM depending on the batch size and LoRA rank (r) configuration.

### 2.2 Data Types (`dtype`)
The `evaluate_models.py` script automatically detects your hardware capability to set the optimal precision:
```python
use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
```
*   **BFloat16 (`torch.bfloat16`):** Highly recommended. Automatically enabled if the system detects an Nvidia Ampere architecture GPU (Compute Capability 8.0+), such as RTX 3000 series, RTX 4000 series, A100, or H100. It prevents underflow/overflow issues common in mixed-precision training.
*   **Float16 (`torch.float16`):** Fallback for older architectures (Turing, Volta).

## 3. Package Dependencies (`pyproject.toml`)

The system relies on specific library versions to ensure compatibility. If installing manually, ensure these match:

*   **Core AI Stack:**
    *   `transformers==4.57.6`: The exact Hugging Face version tested with the Qwen3 architecture.
    *   `accelerate==1.12.0`: Handles device mapping and memory distribution.
    *   `vllm==0.14.0` *(Optional)*: Required only if running high-throughput production servers.
*   **Audio Processing:**
    *   `librosa`, `soundfile`, `sox`: Used for reading, resampling, and manipulating audio arrays before they hit the neural network.
*   **Text Processing (Japanese/Korean inherited from base):**
    *   `nagisa==0.2.11`
    *   `soynlp==0.0.493`

## 4. Evaluation Script Configuration

When running `evaluate_models.py`, you configure the execution via argparse flags.

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--base_model_path` | `str` | `/home/.../Qwen3-ASR-0.6B` | The absolute path to the pre-trained Qwen weights. |
| `--lora_path` | `str` | `/home/.../checkpoint-8213` | The absolute path to your highest-performing LoRA adapter weights. |
| `--eval_file` | `str` | `/home/.../test_1h_random.jsonl` | The manifest file containing the test data. |
| `--num_samples` | `int` | `0` | Used for rapid testing. Set to `10` to only evaluate the first 10 samples. `0` evaluates the entire file. |
| `--results_file` | `str` | `evaluation_results.txt` | Where the final WER/CER matrix and individual prediction logs are saved. |

### Example Execution:
```bash
python evaluate_models.py \
  --base_model_path ./models/Qwen3-ASR-0.6B \
  --lora_path ./finetuning/checkpoint-final \
  --eval_file ./data/test_set.jsonl \
  --results_file ./metrics/final_benchmark.txt
```
