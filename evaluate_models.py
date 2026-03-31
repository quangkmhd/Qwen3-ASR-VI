import argparse
import json
import os
import torch
import jiwer
from tqdm import tqdm
from peft import PeftModel
from qwen_asr import Qwen3ASRModel

def parse_args():
    p = argparse.ArgumentParser("Evaluate Qwen3-ASR Base vs Finetuned")
    p.add_argument("--base_model_path", type=str, default="/home/quangnhvn34/dev/me/ASR/Qwen3-ASR/workspace/base_model/Qwen3-ASR-0.6B")
    p.add_argument("--lora_path", type=str, default="/home/quangnhvn34/dev/me/ASR/Qwen3-ASR/qwen3-asr-finetuning-out/checkpoint-8213")
    p.add_argument("--eval_file", type=str, default="/home/quangnhvn34/dev/me/ASR/Qwen3-ASR/data/dolly-audio-1000h-vietnamese/test_1h_random.jsonl")
    p.add_argument("--num_samples", type=int, default=0, help="Number of samples to evaluate. 0 means all.")
    p.add_argument("--results_file", type=str, default="evaluation_results.txt")
    return p.parse_args()

def load_data(file_path, num_samples=0):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if num_samples > 0 and i >= num_samples:
                break
            data.append(json.loads(line.strip()))
    return data

def evaluate_model(model_wrapper, data):
    references = []
    hypotheses = []
    
    for item in tqdm(data, desc="Evaluating"):
        audio_path = item["audio"]
        text = item["text"]
        
        try:
            # Qwen3ASRModel returns a list of results
            res = model_wrapper.transcribe(audio=audio_path, language="Vietnamese")
            pred_text = res[0].text
            
            references.append(text)
            hypotheses.append(pred_text)
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            
    # Calculate WER and CER
    wer = jiwer.wer(references, hypotheses)
    cer = jiwer.cer(references, hypotheses)
    return wer, cer, references, hypotheses

def main():
    args = parse_args()
    
    print(f"Loading {len(load_data(args.eval_file, args.num_samples))} samples from {args.eval_file}...")
    data = load_data(args.eval_file, args.num_samples)
    
    if not data:
        print("No data found for evaluation!")
        return
        
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    print(f"\n[{'-'*10} BASE MODEL {'-'*10}]")
    print(f"Loading Base Model from {args.base_model_path}...")
    asr_wrapper = Qwen3ASRModel.from_pretrained(
        args.base_model_path,
        dtype=compute_dtype,
        device_map="cuda:0",
        max_inference_batch_size=8,
        max_new_tokens=256,
    )
    
    print("Evaluating Base Model...")
    base_wer, base_cer, refs, base_hyps = evaluate_model(asr_wrapper, data)
    print(f"Base Model - WER: {base_wer:.4f}, CER: {base_cer:.4f}\n")
    
    print(f"\n[{'-'*10} FINETUNED MODEL {'-'*10}]")
    print(f"Loading Finetuned Model (Applying LoRA adapter from {args.lora_path})...")
    # Patch the model with PEFT adapter
    asr_wrapper.model = PeftModel.from_pretrained(asr_wrapper.model, args.lora_path)
    
    print("Evaluating Finetuned Model...")
    ft_wer, ft_cer, _, ft_hyps = evaluate_model(asr_wrapper, data)
    print(f"Finetuned Model - WER: {ft_wer:.4f}, CER: {ft_cer:.4f}\n")
    
    print("\n" + "="*40)
    print("              SUMMARY               ")
    print("="*40)
    print(f"Base Model      -> WER: {base_wer:.4f}, CER: {base_cer:.4f}")
    print(f"Finetuned Model -> WER: {ft_wer:.4f}, CER: {ft_cer:.4f}")
    print("="*40)
    
    # Save the results
    print(f"\nSaving detailed results to {args.results_file}...")
    with open(args.results_file, "w", encoding="utf-8") as f:
        f.write("Evaluation Results\n")
        f.write("==================\n")
        f.write(f"Number of samples evaluated: {len(refs)}\n\n")
        f.write("Summary Matrix:\n")
        f.write(f"- Base Model      WER: {base_wer:.4f} | CER: {base_cer:.4f}\n")
        f.write(f"- Finetuned Model WER: {ft_wer:.4f} | CER: {ft_cer:.4f}\n\n")
        f.write("Sample Predictions (All Samples):\n")
        f.write("-----------------------------\n")
        for i in range(len(refs)):
            f.write(f"Sample {i+1}:\n")
            f.write(f"Reference     : {refs[i]}\n")
            f.write(f"Base Model    : {base_hyps[i]}\n")
            f.write(f"Finetuned Model: {ft_hyps[i]}\n")
            f.write("-" * 40 + "\n")
            
    print("Done!")

if __name__ == "__main__":
    main()
