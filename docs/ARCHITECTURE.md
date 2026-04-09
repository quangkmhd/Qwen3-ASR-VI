# Qwen3-ASR-VI Architecture

## 1. Executive Summary

Qwen3-ASR-VI is an Automatic Speech Recognition (ASR) system specifically optimized and fine-tuned for the Vietnamese language. Built upon the foundation of Alibaba's Qwen-ASR architecture, this project leverages Low-Rank Adaptation (LoRA) to adapt the base multi-lingual model (`Qwen3-ASR-0.6B`) to the phonetic nuances of Vietnamese without requiring full-parameter fine-tuning. The system is designed for high-throughput inference using `accelerate` and `vllm`.

## 2. High-Level System Architecture

The architecture is built heavily on the Hugging Face ecosystem, utilizing state-of-the-art techniques for parameter-efficient fine-tuning (PEFT) and optimized inference.

### 2.1 Core Components

- **Base Foundation Model:** A pre-trained Qwen-ASR model (typically 0.6B parameters), which provides the core acoustic and language understanding.
- **LoRA Adapter (PEFT):** A lightweight set of trained weights (`qwen3-asr-finetuning-out/checkpoint-*`) that are dynamically injected into the base model. This adapter forces the model to specialize in Vietnamese vocabulary and syntax.
- **Audio Processing Pipeline:** Uses `librosa`, `soundfile`, and `sox` to ingest raw audio waveforms (WAV, FLAC, MP3), resample them to the required sample rate (usually 16kHz), and extract acoustic features.
- **Inference Engine:** 
  - *Standard:* Hugging Face `transformers` powered by `accelerate` for multi-GPU distribution.
  - *Optimized:* Integration with `vllm` for extremely high-throughput, batched inference in production server environments.
- **Evaluation Engine:** Uses the `jiwer` library to calculate the industry-standard Word Error Rate (WER) and Character Error Rate (CER) to objectively measure the LoRA adapter's improvement over the base model.

## 3. Data Processing Pipeline

The system includes a robust pipeline for handling massive audio datasets (e.g., 1000h+ corpus).

1.  **Ingestion (`convert_data.py`):** 
    - Raw datasets often come in bulk `.parquet` files where audio is stored as raw bytes alongside transcription text.
    - The script uses `pandas` to read these massive files in chunks.
    - It extracts the raw byte arrays, writes them to disk as standard `.wav` files, and simultaneously constructs a `.jsonl` (JSON Lines) manifest file.
    - *Memory Optimization:* The script explicitly deletes the source `.parquet` files and clears DataFrames from RAM (`del df`) immediately after processing to prevent Out-Of-Memory (OOM) errors on large datasets.
2.  **Formatting:** The output manifest strictly follows the format: `{"audio": "/absolute/path/to.wav", "text": "transcription", "prompt": "Hãy chuyển âm thanh sang văn bản."}`.

## 4. Fine-Tuning & Evaluation Architecture

### 4.1 Parameter-Efficient Fine-Tuning (PEFT)
Instead of updating all 600+ million parameters of the base model, the system freezes the base weights and injects trainable rank decomposition matrices into the Transformer layers. This reduces VRAM requirements during training by ~90% and results in a tiny adapter file (often just a few MBs) that is portable and easily swappable.

### 4.2 Comparative Evaluation (`evaluate_models.py`)
To prove the efficacy of the fine-tuning, the architecture includes a dual-pass evaluation script:
1.  **Pass 1 (Baseline):** Loads the pure `Qwen3-ASR` base model in `bfloat16` precision and transcribes the test set.
2.  **Adapter Injection:** Uses `PeftModel.from_pretrained()` to hot-swap the Vietnamese LoRA weights into the running model in VRAM.
3.  **Pass 2 (Fine-tuned):** Re-transcribes the same test set.
4.  **Metrics:** Calculates and outputs a comparison matrix of WER and CER, demonstrating the delta improvement.
