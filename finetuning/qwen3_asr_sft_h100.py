# Copyright 2024 The Qwen Team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
os.environ["HF_AUDIO_DECODER_NAME"] = "soundfile"  # Avoid torchcodec/FFmpeg dependency

# =========================================================================
# H100 TENSOR CORES OPTIMIZATION
# =========================================================================
import torch
# Kích hoạt TF32 cho tăng tốc độ tính toán ma trận (matmul) và Convolution trên cấu trúc mạng Hopper (H100)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# =========================================================================

try:
    from unsloth import FastLanguageModel
    HAS_UNSLOTH = True
except ImportError:
    HAS_UNSLOTH = False
import argparse
import glob
import shutil
import numpy as np
import scipy.signal
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from transformers import (
    AutoModel,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    GenerationConfig,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset, Audio

from qwen_asr.inference.qwen3_asr import Qwen3ASRModel


def copy_required_hf_files_for_adapter(src_dir: str, dst_dir: str):
    """Copy các file cấu hình cần thiết từ base model sang adapter directory."""
    os.makedirs(dst_dir, exist_ok=True)
    required = [
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "chat_template.json",
        "merges.txt",
        "vocab.json",
    ]
    for fn in required:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, fn))

def _resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio using scipy (no librosa/numba needed)."""
    if orig_sr == target_sr:
        return wav
    gcd = np.gcd(target_sr, orig_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    return scipy.signal.resample_poly(wav, up, down).astype(np.float32)


def load_audio(path_or_bytes: Union[str, bytes, dict], sr: int = 16000):
    import io
    import soundfile as sf

    if isinstance(path_or_bytes, dict) and "bytes" in path_or_bytes and path_or_bytes["bytes"] is not None:
        with io.BytesIO(path_or_bytes["bytes"]) as f:
            wav, _sr = sf.read(f, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)  # stereo → mono
        return _resample(wav, _sr, sr)
    elif isinstance(path_or_bytes, str):
        wav, _sr = sf.read(path_or_bytes, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return _resample(wav, _sr, sr)
    elif isinstance(path_or_bytes, dict) and "array" in path_or_bytes:
        wav = path_or_bytes["array"]
        _sr = path_or_bytes.get("sampling_rate", sr)
        if isinstance(wav, np.ndarray) and wav.ndim > 1:
            wav = wav.mean(axis=1)
        return _resample(np.asarray(wav, dtype=np.float32), _sr, sr)
    return path_or_bytes


def get_audio_duration(audio_item, sr: int = 16000) -> float:
    if isinstance(audio_item, dict):
        if "array" in audio_item:
            return len(audio_item["array"]) / audio_item.get("sampling_rate", sr)
        elif "bytes" in audio_item:
            try:
                import io, soundfile as sf
                with io.BytesIO(audio_item["bytes"]) as f:
                    info = sf.info(f)
                return info.duration
            except Exception:
                return -1
    elif isinstance(audio_item, np.ndarray):
        return len(audio_item) / sr
    return -1


def make_audio_filter(min_dur: float = 0.5, max_dur: float = 30.0, sr: int = 16000):
    def _filter(ex: Dict[str, Any]) -> bool:
        audio = ex.get("audio")
        if audio is None:
            return False
        text = ex.get("text", "")
        if not text or not text.strip():
            return False
        dur = get_audio_duration(audio, sr=sr)
        if dur < 0:
            return True
        return min_dur <= dur <= max_dur
    return _filter


def build_prefix_messages(prompt: str, audio_array):
    return [
        {"role": "system", "content": prompt or ""},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": audio_array},
            ],
        },
    ]


def make_preprocess_fn_prefix_only(processor, language="Vietnamese"):
    def _preprocess(ex: Dict[str, Any]) -> Dict[str, Any]:
        prompt = "You are a helpful assistant."
        target_text = f"language {language}<asr_text>{ex['text']}"
        return {
            "prefix_text": processor.apply_chat_template(
                build_prefix_messages(prompt, None), add_generation_prompt=True
            ),
            "target": target_text,
            "audio": ex["audio"],
        }
    return _preprocess


@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]

        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]

        audios = [load_audio(f["audio"], sr=self.sampling_rate) for f in features]

        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )

        target_with_eos = [tgt + eos for tgt in targets]
        target_encodings = self.processor.tokenizer(
            target_with_eos, add_special_tokens=False
        )
        target_lens = [len(ids) for ids in target_encodings["input_ids"]]

        full_non_pad_lens = full_inputs["attention_mask"].sum(dim=1).tolist()

        labels = full_inputs["input_ids"].clone()
        for i in range(len(features)):
            prefix_len = int(full_non_pad_lens[i]) - target_lens[i]
            if prefix_len > 0:
                labels[i, :prefix_len] = -100

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        full_inputs["labels"] = labels
        return full_inputs


class CastFloatInputsTrainer(Trainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        # Qwen3-ASR feature extractor output could be float32,
        # ensure numerical stability using dtype conversion logic
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor) and v.dtype == torch.float16:
                inputs[k] = v.to(torch.bfloat16)  # H100 loves bfloat16
        
        if num_items_in_batch is not None:
             return super().training_step(model, inputs, num_items_in_batch)
        return super().training_step(model, inputs)


class MakeEveryCheckpointInferableCallback(TrainerCallback):
    def __init__(self, base_model_path):
        self.base_model_path = base_model_path

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_index_0:
            checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            copy_required_hf_files_for_adapter(self.base_model_path, checkpoint_dir)


def parse_args():
    p = argparse.ArgumentParser("Qwen3-ASR Finetuning - H100 OPTIMIZED")

    # Production Paths
    p.add_argument("--model_path", type=str, default="workspace/base_model/Qwen3-ASR-0.6B", help="Base model directory")
    p.add_argument("--train_file", type=str, default="data/dolly-audio-1000h-vietnamese/data/*.parquet", help="JSONL/Parquet/Glob pattern")
    p.add_argument("--eval_file", type=str, default="", help="Evaluation file (optional)")
    p.add_argument("--output_dir", type=str, default="../workspace/adapters/qwen3_asr_h100_optimized", help="Output adapter directory")

    # Audio
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--language", type=str, default="Vietnamese")

    # Streaming & Efficiency
    p.add_argument("--streaming", type=int, default=1, help="Use streaming mode (1=True, 0=False). Strongly recommended for >100GB data.")
    p.add_argument("--max_steps", type=int, default=20000, help="Max training steps")
    p.add_argument("--shuffle_buffer", type=int, default=1000)

    # Audio Duration Filter
    p.add_argument("--min_audio_dur", type=float, default=0.5, help="Audio ngắn hơn (giây) sẽ bị loại")
    p.add_argument("--max_audio_dur", type=float, default=30.0, help="Audio dài hơn (giây) sẽ bị loại")

    # DataLoader (H100 can handle massive dataloaders)
    p.add_argument("--num_workers", type=int, default=8, help="H100 processing needs faster dataloader")

    # GPU Hyper-params (Tăng batch size vì VRAM H100 quá lớn)
    p.add_argument("--batch_size", type=int, default=8, help="Micro batch size: Tăng lên 8 thay vì 2 để chạy nhanh hơn trên 80G")
    p.add_argument("--grad_acc", type=int, default=4, help="Gradient accumulation")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--log_steps", type=int, default=10)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--warmup_ratio", type=float, default=0.02)

    # H100 Specific toggles
    p.add_argument("--use_4bit", type=int, default=0, help="0=Disable, 1=Enable. H100 nên dùng 0 (native BF16) thay vì 4bit.")
    p.add_argument("--use_flash_attn", type=int, default=1, help="Sử dụng Flash Attention 2 natively (0=Disable, 1=Enable)")

    # Save
    p.add_argument("--save_strategy", type=str, default="steps")
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=3)

    # Resume
    p.add_argument("--resume_from", type=str, default="")

    return p.parse_args()


def main():
    global HAS_UNSLOTH
    args_cli = parse_args()

    # VRAM H100 luôn được khai thác tốt nhất dưới BFloat16 do tương thích Native Tensor Cores Hopper
    compute_dtype = torch.bfloat16 

    bnb_config = None
    if args_cli.use_4bit == 1:
        print("Cảnh báo: Đang sử dụng 4-bit quantization trên H100. Đề nghị cân nhắc dùng --use_4bit 0 để tăng FPS.")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype
        )

    model_kwargs = {
        "device_map": "auto",
        "torch_dtype": torch.bfloat16,
    }
    
    if args_cli.use_flash_attn == 1:
        model_kwargs["attn_implementation"] = "flash_attention_2"
        print("✅ Đã bật kiến trúc Flash Attention 2 native cho H100.")

    print(f"Loading base wrapper model from {args_cli.model_path}...")
    asr_wrapper = Qwen3ASRModel.from_pretrained(
        args_cli.model_path,
        quantization_config=bnb_config,
        **model_kwargs
    )
    
    model = asr_wrapper.model.thinker
    processor = asr_wrapper.processor

    if HAS_UNSLOTH:
        print("Công nghệ Unsloth PEFT được phát hiện. Tối ưu cho H100...")
        try:
            model = FastLanguageModel.get_peft_model(
                model,
                r=16,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_alpha=16,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth", 
                random_state=3407,
            )
        except Exception as e:
            print(f"Unsloth failed: {e}. Falling back to standard PEFT.")
            HAS_UNSLOTH = False

    if not HAS_UNSLOTH:
        print("Đang áp dụng loại Standard PEFT LoRA thay thế Unsloth...")
        from peft import LoraConfig, get_peft_model
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        peft_config = LoraConfig(
            r=16,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(model, peft_config)

    model.generation_config = GenerationConfig.from_model_config(model.config)

    train_files = glob.glob(args_cli.train_file)
    if not train_files:
        raise ValueError(f"No files found for pattern: {args_cli.train_file}")
    
    train_ext = train_files[0].split(".")[-1].lower()
    train_fmt = "parquet" if train_ext == "parquet" else "json"

    if train_fmt == "parquet":
        try:
            import pyarrow.parquet as pq
            total_rows = sum(pq.read_metadata(f).num_rows for f in train_files)
            num_gpus = max(1, torch.cuda.device_count())
            global_batch_size = args_cli.batch_size * args_cli.grad_acc * num_gpus
            computed_max_steps = int((total_rows * args_cli.epochs) / global_batch_size)
            args_cli.max_steps = computed_max_steps
            print("="*60)
            print(f"AUTO-CALCULATED max_steps = {computed_max_steps}")
            print(f"Total Rows: {total_rows:,} | Epochs: {args_cli.epochs} | Global Batch Size: {global_batch_size}")
            print("="*60)
        except Exception as e:
            print(f"Warning: Failed to auto-calculate max_steps from parquet ({e}), using default {args_cli.max_steps}")

    print(f"Loading dataset in {'streaming' if args_cli.streaming else 'normal'} mode...")
    raw_ds = load_dataset(
        train_fmt,
        data_files={"train": train_files},
        streaming=bool(args_cli.streaming)
    )

    eval_dataset_raw = None
    if args_cli.eval_file:
        val_files = glob.glob(args_cli.eval_file)
        if val_files:
            val_ds = load_dataset(train_fmt, data_files={"validation": val_files}, streaming=bool(args_cli.streaming))
            eval_dataset_raw = val_ds["validation"]

    train_dataset_raw = raw_ds["train"]

    import datasets.config
    datasets.config.TORCHCODEC_AVAILABLE = False

    if "audio" in train_dataset_raw.features:
        train_dataset_raw = train_dataset_raw.cast_column("audio", Audio(decode=False))
    if eval_dataset_raw is not None and "audio" in eval_dataset_raw.features:
        eval_dataset_raw = eval_dataset_raw.cast_column("audio", Audio(decode=False))

    audio_filter = make_audio_filter(
        min_dur=args_cli.min_audio_dur,
        max_dur=args_cli.max_audio_dur,
        sr=args_cli.sr,
    )
    train_dataset_raw = train_dataset_raw.filter(audio_filter)
    if eval_dataset_raw is not None:
        eval_dataset_raw = eval_dataset_raw.filter(audio_filter)

    preprocess_fn = make_preprocess_fn_prefix_only(processor, language=args_cli.language)
    train_dataset = train_dataset_raw.map(preprocess_fn)
    eval_dataset = eval_dataset_raw.map(preprocess_fn) if eval_dataset_raw is not None else None

    if args_cli.streaming:
        train_dataset = train_dataset.shuffle(buffer_size=args_cli.shuffle_buffer, seed=3407)

    collator = DataCollatorForQwen3ASRFinetuning(processor=processor, sampling_rate=args_cli.sr)

    training_args = TrainingArguments(
        output_dir=args_cli.output_dir,
        per_device_train_batch_size=args_cli.batch_size,
        gradient_accumulation_steps=args_cli.grad_acc,
        learning_rate=args_cli.lr,
        num_train_epochs=args_cli.epochs if not args_cli.streaming else 1,
        max_steps=args_cli.max_steps if args_cli.streaming else -1,
        logging_steps=args_cli.log_steps,
        lr_scheduler_type=args_cli.lr_scheduler_type,
        warmup_ratio=args_cli.warmup_ratio,
        dataloader_num_workers=0 if args_cli.streaming else args_cli.num_workers,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args_cli.save_steps if eval_dataset is not None else None,
        save_strategy=args_cli.save_strategy,
        save_steps=args_cli.save_steps,
        save_total_limit=args_cli.save_total_limit,
        save_safetensors=True,
        bf16=True, # Bắt buộc bf16 khi dùng GPUs tiên tiến (Hopper H100)
        fp16=False,
        optim="adamw_torch_fused", # Tối ưu hóa memory bandwidth - Cực nhanh trên H100
        report_to="tensorboard",
        remove_unused_columns=False,
        dataloader_pin_memory=True, # Pin mem giúp vận chuyển buffer vào H100 lẹ hơn
    )

    def _sanitize_config(cfg):
        for key, value in list(vars(cfg).items()):
            if isinstance(value, torch.dtype):
                setattr(cfg, key, str(value))
            elif hasattr(value, '__dict__') and not key.startswith('_'):
                _sanitize_config(value)
    if hasattr(model, "config"):
        _sanitize_config(model.config)

    trainer = CastFloatInputsTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=processor.tokenizer,
        callbacks=[MakeEveryCheckpointInferableCallback(base_model_path=args_cli.model_path)],
    )

    print("🚀 Bắt đầu quá trình huấn luyện tối ưu trên H100...")
    train_result = trainer.train(resume_from_checkpoint=args_cli.resume_from if args_cli.resume_from else None)

    metrics = {}
    if eval_dataset is not None:
        print("Đang đánh giá mô hình trên tập validation...")
        metrics = trainer.evaluate()

    if trainer.args.process_index == 0:
        import datetime, json
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")

        if "eval_loss" in metrics:
            metric_str = f"valloss_{metrics['eval_loss']:.3f}"
        elif hasattr(train_result, "metrics") and "train_loss" in train_result.metrics:
            metric_str = f"trainloss_{train_result.metrics['train_loss']:.3f}"
        else:
            metric_str = "no_loss"

        release_folder_name = f"release_{timestamp}_{metric_str}"
        final_save_dir = os.path.join(args_cli.output_dir, release_folder_name)

        model.save_pretrained(final_save_dir)
        processor.tokenizer.save_pretrained(final_save_dir)
        copy_required_hf_files_for_adapter(args_cli.model_path, final_save_dir)

        metadata = {
            "timestamp": timestamp,
            "base_model": args_cli.model_path,
            "train_dataset_path": args_cli.train_file,
            "eval_dataset_path": args_cli.eval_file if args_cli.eval_file else None,
            "language": args_cli.language,
            "h100_optimizations": {
                "tf32_enabled": torch.backends.cuda.matmul.allow_tf32,
                "flash_attention_2": bool(args_cli.use_flash_attn),
                "bf16_native": True,
                "quantized_4bit": bool(args_cli.use_4bit),
                "adam_fused": True,
            },
            "audio_filter": {
                "min_duration_s": args_cli.min_audio_dur,
                "max_duration_s": args_cli.max_audio_dur,
            },
            "metrics": metrics if metrics else (
                train_result.metrics if hasattr(train_result, "metrics") else {}
            ),
            "hyperparameters": {
                "batch_size": args_cli.batch_size,
                "grad_acc": args_cli.grad_acc,
                "effective_batch_size": args_cli.batch_size * args_cli.grad_acc,
                "learning_rate": args_cli.lr,
                "epochs": args_cli.epochs,
                "max_steps": args_cli.max_steps,
                "streaming": bool(args_cli.streaming),
                "lr_scheduler": args_cli.lr_scheduler_type,
                "warmup_ratio": args_cli.warmup_ratio,
            },
        }
        with open(os.path.join(final_save_dir, "training_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=4)

        print(f"============================================================")
        print(f"🎉 Training complete! H100 Optimized Adapter saved to {final_save_dir}")
        print(f"📄 Metadata saved: {final_save_dir}/training_metadata.json")
        print(f"============================================================")

if __name__ == "__main__":
    main()
