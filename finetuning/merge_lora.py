import argparse
import torch
import os
import json
from peft import PeftModel
from qwen_asr import Qwen3ASRModel
from transformers import AutoProcessor

def generate_product_name(adapter_dir):
    """Đọc giấy khai sinh của Model để đúc ra Tên Độc Quyền chuẩn Product tự động"""
    metadata_path = os.path.join(adapter_dir, "training_metadata.json")
    
    # 1. Bắt Version từ tên Thư mục mẹ (VD: qwen3_asr_0.6b_v3 -> v3)
    parent_dir = os.path.basename(os.path.dirname(os.path.normpath(adapter_dir)))
    version = "vX"
    if "_v" in parent_dir:
        version = "V" + parent_dir.split("_v")[-1]

    # 2. Đọc file metadata JSON
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
            
        timestamp = meta.get("timestamp", "NoTime")
        metrics = meta.get("metrics", {})
        
        # 3. Lọc chỉ số Loss (ưu tiên Eval Loss)
        loss_str = "NoLoss"
        if metrics is not None:
            if "eval_loss" in metrics:
                loss_str = f"{metrics['eval_loss']:.3f}"
            elif "train_loss" in metrics and metrics['train_loss'] != "N/A":
                loss_str = f"{metrics['train_loss']:.3f}"

        # 4. Trả về format Tên chuẩn mực ngắn gọn: Qwen3-ASR-0.6B_0.751_V3
        return f"Qwen3-ASR-0.6B_{loss_str}_{version}"
    
    return f"Qwen3-ASR-0.6B_Unknown_{version}"

def main():
    parser = argparse.ArgumentParser(description="Gộp (Merge) LoRA Adapter vào Base Model thành 1 khối duy nhất")
    parser.add_argument("--base_model", type=str, default="../workspace/base_model/Qwen3-ASR-0.6B", help="Thư mục chứa Base Model")
    parser.add_argument("--adapter_dir", type=str, required=True, help="Thư mục chứa Adapter (VD: release_2026...)")
    parser.add_argument("--export_dir", type=str, default="../workspace/merged_models", help="Thư mục kho lớn chứa TẤT CẢ các model xuất xưởng")

    args = parser.parse_args()

    # TỰ ĐỘNG KHỞI TẠO TÊN GÓI SẢN PHẨM HOÀN CHỈNH
    product_name = generate_product_name(args.adapter_dir)
    final_output_path = os.path.join(args.export_dir, product_name)
    
    os.makedirs(final_output_path, exist_ok=True)

    print(f"==================================================")
    print(f"🌟 TIẾN TRÌNH SẢN XUẤT MODEL: {product_name}")
    print(f"==================================================")
    
    print(f"[1/4] Đang nạp Base Model gốc từ {args.base_model} (Mức FP16)...")
    base_model = Qwen3ASRModel.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    print(f"[2/4] Đang nạp Não Adapter (LoRA) từ {args.adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)

    print("[3/4] Đang Gộp (Merge) LoRA vào Base Model. Xin chờ ít phút...")
    merged_model = model.merge_and_unload()

    print(f"[4/4] Đang xuất file Trọng số nguyên khối ra thư mục: {final_output_path}...")
    merged_model.save_pretrained(final_output_path)
    
    processor = AutoProcessor.from_pretrained(args.base_model)
    processor.save_pretrained(final_output_path)

    print(f"\n✅ ĐÃ ĐÚC KHUÔN THÀNH CÔNG!")
    print(f"👉 Vị trí Full Model của bạn: {final_output_path}")

if __name__ == "__main__":
    main()
