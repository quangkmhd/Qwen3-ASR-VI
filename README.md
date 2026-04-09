# Qwen3-ASR-VI (Vietnamese)

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-v4.37+-FFD21E?style=flat-square&logo=huggingface&logoColor=white)
![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg?style=flat-square)

A powerful, fine-tuned adaptation of the Qwen3-ASR model specifically optimized for Vietnamese speech recognition and alignment. Built for AI researchers and developers needing high-accuracy transcription, dialect support, and forced alignment for complex Vietnamese audio. Achieves exceptional Word Error Rates (WER) on regional benchmarks and scales easily with vLLM backends.

![Qwen3 Vietnamese ASR Alignment Demo](assets/demo.png)

## Key Features

- **Transcribe Vietnamese speech with state-of-the-art accuracy** leveraging the robust Qwen3-ASR base architecture and deep fine-tuning.
- **Align text and speech perfectly** using a novel non-autoregressive forced-alignment model, generating precise timestamp pairs.
- **Deploy effortlessly at scale** using the vLLM backend for ultra-high-throughput, batched audio inference.
- **Stream audio dynamically** with built-in API support and Gradio web UIs, perfect for real-time meeting transcription.
- **Fine-tune custom dialects easily** using the provided comprehensive `convert_data.py` and `evaluate_models.py` toolchains.
- **Process audio universally** with wide format support (WAV, FLAC, MP3) backed by `librosa` and `soundfile`.

## Quick Start

Get the Vietnamese Qwen3-ASR model transcribing your local audio files in under 5 minutes.

**1. Install the package**
```bash
pip install -e .
```

**2. Run quick inference**
```python
from qwen_asr import QwenASRPipeline

# Initialize the pipeline
pipeline = QwenASRPipeline("Qwen/Qwen3-ASR-0.6B")

# Transcribe an audio file
result = pipeline("assets/vietnamese_sample.wav")
print(result["text"])
```

**Expected Output:**
```text
Xin chào, đây là hệ thống nhận dạng giọng nói tiếng Việt độ chính xác cao.
```
*The model loaded successfully and transcribed the Vietnamese WAV file perfectly in a single forward pass.*

## Installation

### Method 1: Using pip (Standard)
```bash
git clone https://github.com/your-org/Qwen3-ASR-VI.git
cd Qwen3-ASR-VI
pip install -e .
```

### Method 2: High-Throughput Setup (vLLM)
For production deployment, install the optional vLLM dependencies.
```bash
pip install -e .[vllm]
```

### Method 3: Using Docker
```bash
cd docker
docker build -t qwen3-asr-vi .
docker run --gpus all -p 7860:7860 qwen3-asr-vi qwen-asr-demo
```

## Usage Examples

### 1. Basic Audio Transcription
Process a single file for offline transcription.
```python
from qwen_asr import QwenASR

model = QwenASR.from_pretrained("Qwen/Qwen3-ASR-1.7B")
transcription = model.transcribe("path/to/meeting.flac", language="vi")
print("Transcript:", transcription)
```
*Explanation: We explicitly set `language="vi"` to ensure the model's language identification biases towards Vietnamese phonemes.*

### 2. High-Performance Batch Inference with vLLM
Process hundreds of files efficiently using the vLLM backend.
```python
from qwen_asr.backend import vLLMASRBackend

backend = vLLMASRBackend(model_name="Qwen/Qwen3-ASR-0.6B", tensor_parallel_size=2)
audio_files = ["audio1.wav", "audio2.wav", "audio3.wav"]
results = backend.transcribe_batch(audio_files)

for res in results:
    print(res["file"], res["text"])
```
*Explanation: Utilizing `tensor_parallel_size` splits the model across GPUs, maximizing throughput for large datasets.*

### 3. Launching the Streaming Demo UI
Start a Gradio web interface to test the model with your microphone.
```bash
qwen-asr-demo-streaming --model_path Qwen/Qwen3-ASR-0.6B --host 0.0.0.0 --port 8080
```
*Explanation: This command instantly spins up a web server. Open your browser, hit "Record", and watch the transcript appear in real-time.*

### 4. Data Conversion for Fine-tuning
Prepare your custom Parquet datasets for training.
```bash
python convert_parquet_to_jsonl.py \
    --input data/custom_dialect.parquet \
    --output data/train.jsonl
```
*Explanation: Prepares data into the strict JSONL format required by the Qwen fine-tuning scripts.*

## Troubleshooting

**Error: `OutOfMemoryError: CUDA out of memory.`**
* **Cause**: Processing too long of an audio file or batch size is too high for your GPU.
* **Fix**: Use chunking for audio files > 30 seconds, or reduce the batch size. For vLLM, adjust the `gpu_memory_utilization` flag.

**Error: `ModuleNotFoundError: No module named 'vllm'`**
* **Cause**: The optional vLLM backend was not installed.
* **Fix**: Run `pip install -e .[vllm]`. Note that vLLM requires a Linux environment and a compatible NVIDIA GPU.

**Error: Poor transcription quality or hallucinated text.**
* **Cause**: The audio is too noisy or the language ID failed.
* **Fix**: Force the language token to Vietnamese by passing `language="vi"` in your inference call, and ensure the audio is sampled at 16kHz.

## 📚 Documentation Links

### 🏗️ [System Architecture](./docs/ARCHITECTURE.md)
Uncover the sophisticated design of our Vietnamese-optimized Qwen3-ASR adaptation. This blueprint details the integration of the novel non-autoregressive forced-alignment model and how it perfectly pairs text with speech timestamps. Learn how the architecture is specifically tuned to handle regional dialects while seamlessly scaling on high-throughput vLLM backends.

### 🔌 [API Reference](./docs/API_REFERENCE.md)
Explore the exact endpoints and programming interfaces that drive our ASR pipelines. This comprehensive guide details the exhaustive API payloads required for both single-file offline transcription and dynamic streaming via Gradio. Discover how to leverage the batched audio inference capabilities and inject specific language tokens for flawless recognition.

### ⚙️ [Configuration Guide](./docs/CONFIGURATION.md)
Master the deployment and fine-tuning parameters of the Qwen3-ASR-VI model. This manual provides an exhaustive breakdown of hyperparameter tuning, data conversion scripts, and vLLM tensor parallel sizes. Learn how to securely configure your GPU memory utilization and efficiently prep custom Parquet datasets to achieve state-of-the-art Word Error Rates.

## Contributing

We encourage contributions to improve Vietnamese dialect support and forced alignment accuracy!
1. Fork the repository.
2. Create a branch (`git checkout -b feature/better-alignment`).
3. Ensure your code passes standard linting and formatting.
4. Submit a Pull Request describing your changes and any WER improvements on standard test sets.

## License

Licensed under the Apache 2.0 License. You may freely use, modify, and distribute this model for both academic and commercial purposes.

## Credits

Built upon the incredible foundation laid by the Alibaba Qwen Team. Adapted and fine-tuned for the Vietnamese language community.
