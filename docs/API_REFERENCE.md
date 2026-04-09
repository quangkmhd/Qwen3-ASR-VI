# Qwen3-ASR-VI API Reference

## 1. Overview
The Qwen3-ASR-VI package provides both Command Line Interfaces (CLI) for immediate usage and a Python API for integration into larger audio processing pipelines.

## 2. Command Line Interfaces (CLI)

When the package is installed via `pip install .`, it registers several entry points defined in `pyproject.toml`.

### `qwen-asr-demo`
*   **Description:** Launches a local Gradio web UI for uploading audio files or recording from the microphone to test the ASR capabilities.
*   **Usage:** `qwen-asr-demo`

### `qwen-asr-demo-streaming`
*   **Description:** Launches a real-time, streaming version of the Gradio UI, designed to transcribe speech continuously as it is spoken.
*   **Usage:** `qwen-asr-demo-streaming`

### `qwen-asr-serve`
*   **Description:** Starts a Flask or vLLM-backed HTTP server exposing a REST API for ASR inference, suitable for production backends.
*   **Usage:** `qwen-asr-serve`

## 3. Core Python Scripts

These scripts are located in the project root and manage the data lifecycle and model evaluation.

### `convert_data.py`
Converts huggingface-style `.parquet` audio datasets into the `jsonl` + `.wav` format required by the training pipeline.
*   **Function:** `convert_dataset(parquet_dir, output_dir, jsonl_name="train.jsonl", wav_dir_name="wav_files")`
    *   `parquet_dir`: Directory containing the raw `.parquet` files.
    *   `output_dir`: Where to save the extracted `.wav` files and the manifest.
    *   *Note:* This script aggressively manages memory by deleting `.parquet` files as soon as they are successfully converted.

### `evaluate_models.py`
A comprehensive benchmarking tool that runs a test dataset through both the base model and the LoRA-adapted model to calculate WER and CER.
*   **Command Line Arguments:**
    *   `--base_model_path`: Path to the downloaded Hugging Face model (e.g., Qwen3-ASR-0.6B).
    *   `--lora_path`: Path to the trained PEFT adapter checkpoint.
    *   `--eval_file`: Path to the `.jsonl` test dataset manifest.
    *   `--num_samples` (int): Limit evaluation to X samples (0 = all). Default: 0.
    *   `--results_file`: Where to save the detailed text report. Default: `evaluation_results.txt`.

## 4. Core Python API

If you are importing the package into your own Python code, the primary interface is the `Qwen3ASRModel` wrapper.

### Class: `qwen_asr.Qwen3ASRModel`

The main inference wrapper for the system.

*   **`from_pretrained(model_path, dtype, device_map, max_inference_batch_size, max_new_tokens)`**
    *   **Description:** Class method to instantiate and load the model weights into VRAM.
    *   **Parameters:**
        *   `model_path` (str): Hugging Face repo ID or local path.
        *   `dtype` (torch.dtype): Computation type. Recommends `torch.bfloat16` for Ampere GPUs (RTX 30xx/40xx/A100), otherwise `torch.float16`.
        *   `device_map` (str): E.g., `"cuda:0"`.
    *   **Returns:** An initialized `Qwen3ASRModel` instance.

*   **`transcribe(audio: str, language: str = "Vietnamese") -> List[ResultObject]`**
    *   **Description:** The primary inference method.
    *   **Parameters:**
        *   `audio` (str): Absolute or relative path to the `.wav`, `.mp3`, or `.flac` file.
        *   `language` (str): A hint to the model to force a specific language output.
    *   **Returns:** A list of result objects. The primary transcribed text can be accessed via `result[0].text`.
