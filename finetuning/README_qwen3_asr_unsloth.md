# Hướng dẫn Fine-tune Qwen3-ASR với Unsloth (Tối ưu 8GB VRAM)

Tài liệu này giải thích chi tiết về tệp mã nguồn `qwen3_asr_sft_unsloth.py` - phiên bản được tối ưu hoá từ `qwen3_asr_sft.py` gốc để có thể chạy mượt mà trên các card đồ hoạ phổ thông (như **RTX 4060 8GB VRAM**) với thư viện [Unsloth](https://github.com/unslothai/unsloth).

## 1. Các tính năng và Thay đổi chính

Phiên bản này mang lại khả năng tiết kiệm VRAM tối đa (~70%) và huấn luyện lặp đi lặp lại nhiều vòng mà không hao tốn tài nguyên ổ cứng. Các tính năng cốt lõi bao gồm:

*   **Tính toán 4-Bit (BitsAndBytes):** LLM cơ sở được ép nén dưới dạng 4-bit (`nf4` quantization) trực tiếp lúc tải. Mô hình ~2B hoặc ~7B parameters giờ đây dễ dàng nhét vừa vào không gian 8GB VRAM.
*   **Unsloth LoRA Injection:** Thay vì dùng PEFT của HuggingFace, hệ thống sử dụng `FastLanguageModel.get_peft_model` của Unsloth để kích hoạt các nhân Triton cực nhanh. Kèm theo đó là `use_gradient_checkpointing="unsloth"` giúp giảm 30% VRAM offloading.
*   **Optimizer siêu nhẹ:** Chuyển đổi bộ tối ưu hóa thành dạng 8-bit (`adamw_8bit`) để thu nhỏ kích thước của các states (Optimizer states thường chiếm một lượng VRAM khổng lồ).
*   **Checkpointing thông minh (Chỉ lưu Adapter):** Script này đã được chỉnh sửa để **bỏ qua việc sao chép lại lớp model khổng lồ gốc**, thay vào đó mỗi chu kỳ Checkpoint (Save Steps) đều chỉ lưu cấu hình LoRA Adapter (`adapter_model.safetensors`, `adapter_config.json`, và các file tokenizer thiết yếu). 
*   **Dataset Tracking (Nhật ký Huấn Luyện):** Tự động sinh file `training_metadata.json` ở thư mục xuất phẩm để lưu lại rõ lịch sử "Đã train với tập dữ liệu nào", giúp quản lý Data các phiên bản về sau không bị loạn.

## 2. Thông số khuyên dùng (Hyper-parameters) cho 8GB VRAM
...
## 3. Cấu trúc Thư mục Production (Workspace)

Để hệ thống lưu trữ gọn gàng và dễ dàng quản lý cho nhiều lần học (các bản release khác nhau), code mặc định sử dụng cấu trúc thư mục sau:

```text
Qwen3-ASR/
├── workspace/                     # Nơi chứa toàn bộ dữ liệu chạy thực tế
│   ├── base_model/                # Model gốc tải về để chạy Offline (Local)
│   │   └── Qwen3-ASR-0.6B/ 
│   ├── data/                      
│   │   ├── raw/                   # Wav files gốc (hoạt động lưu trữ của bạn)
│   │   └── processed/             # Jsonl đã làm sạch (vd: train_v1.jsonl, eval_v1.jsonl)
│   ├── adapters/                  # Trọng số LoRA xuất ra theo phiện bản
│   │   ├── qwen3_asr_0.6b_v1/     # Bản finetune lần 1
│   │   └── qwen3_asr_0.6b_v2/     # Bản finetune lần 2 (resume từ v1)
├── finetuning/
│   ├── qwen3_asr_sft_unsloth.py
│   └── README_qwen3_asr_unsloth.md
```

## 4. Cách sử dụng (Training Workflows)

### Lần chạy đầu tiên (Initial Fine-tuning - v1)
Sử dụng dữ liệu huấn luyện đợt 1 và xuất ra thư mục adapter `v1`:

```bash
python qwen3_asr_sft_unsloth.py \
    --model_path ../workspace/base_model/Qwen3-ASR-0.6B \
    --train_file ../workspace/data/processed/train_v1.jsonl \
    --eval_file ../workspace/data/processed/eval_v1.jsonl \
    --output_dir ../workspace/adapters/qwen3_asr_0.6b_v1
```

Sau bước này, phần mềm sẽ lưu LoRA weights cuối cùng kèm Timestamp Loss vào thư mục `../workspace/adapters/qwen3_asr_0.6b_v1/release_<ThờiGian>_valloss_<GiáTrịLoss>`. 

### Huấn luyện tiếp tục đợt 2 (Iterative / Resume - v2)
Khi bạn có thêm dữ liệu mới (`train_v2.jsonl`) và muốn học đè lên bản v1, hãy trỏ output sang thư mục `v2` và resume từ Checkpoint của `v1`:

```bash
python qwen3_asr_sft_unsloth.py \
    --model_path ../workspace/base_model/Qwen3-ASR-0.6B \
    --train_file ../workspace/data/processed/train_v2.jsonl \
    --eval_file ../workspace/data/processed/eval_v2.jsonl \
    --output_dir ../workspace/adapters/qwen3_asr_0.6b_v2 \
    --resume_from ../workspace/adapters/qwen3_asr_0.6b_v1/checkpoint-<số_step_cuối_cùng>
```
*Lưu ý: Bạn có thể tìm số step cuối cùng trong vòng lặp v1 bằng cách mở thư mục v1 ra.*

## 5. Gỡ lỗi (Troubleshooting)

1.  **Lỗi `RuntimeError: Cannot patch forward`**:
    *   Nguyên do xảy ra bởi vì Base Model không khớp với hệ thống Wrapper bạn đang xây dựng (mất đi subclass `.thinker`). Đảm bảo bạn bám sát cấu hình model `Qwen/Qwen3-ASR-0.6B` đang làm việc trên file cũ.
2.  **Lỗi CUDA Out of Memory (OOM)**:
    *   Sự cố này thường do `max_seq_length` bị dội lên quá nhanh từ các đoạn audio siêu dài (Length > 30 giây rải rác trong JSONL). 
    *   *Cách khắc phục*: Ép `batch_size` xuống `1` và tăng `grad_acc` lên `16`. Lọc bỏ các Audio quá dài bằng Bash script.
3.  **Lỗi PEFT Fallback**:
    *   Nếu bạn thấy log báo "Unsloth optimization failed... Falling back to standard Huggingface PEFT", đây là tính năng An Toàn tự kích hoạt, model của bạn vẫn sẽ fine-tune cực kỳ tốt (vừa khít 8GB) nhờ mã LoRA tiêu chuẩn!

## 6. Ví dụ Đầu ra (Output Examples)

### Cấu trúc Thư mục Output (Sau khi huấn luyện v1 xong)

Thư mục `qwen3_asr_0.6b_v1` sẽ CHỈ lưu cấu hình Adapter siêu nhẹ của LoRA thay vì toàn bộ LLM gốc. 

```text
qwen3_asr_0.6b_v1/
├── checkpoint-200/
│   ├── adapter_model.safetensors  # Trọng số LoRA sinh ra (Chỉ vài chục MB)
│   ├── rng_state.pth              # Các state phục vụ cho việc Resume
│   ├── optimizer.pt               # State của adamw_8bit
│   └── ... 
└── release_20260320_1530_valloss_0.751/   # Bản lưu PRODUCTION tự động chèn Timestamp và Loss
    ├── training_metadata.json     # [QUAN TRỌNG] Chứa đường dẫn file DATA đã dùng để train!
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── ... (Các file tokenizer/processor để chạy Inference)
```
*Lưu ý: Dung lượng LoRA khá nhỏ nhắn (dưới 200MB).*

### Ví dụ Log Terminal lúc đang training (Training Status)

Trong quá trình training, do dùng Trainer của HuggingFace, trên cửa sổ console bạn sẽ thấy bản theo dõi step và Loss:

```log
Loading base wrapper model in 4-bit...
Applying Unsloth FastLanguageModel PEFT...
{'loss': 2.145, 'learning_rate': 1.8e-05, 'epoch': 0.12}
{'loss': 1.841, 'learning_rate': 1.5e-05, 'epoch': 0.25}
{'loss': 1.250, 'learning_rate': 1.0e-05, 'epoch': 0.50}
...
[resume] resume_from_checkpoint = ./qwen_asr_adapters/checkpoint-200
```
Loss sẽ giảm dần từ `>2.0` xuống `<1.0` tuỳ theo lượng và độ sạch dữ liệu của `train.jsonl` ban đầu.

### Ví dụ Dữ liệu Đầu vào (`train.jsonl`)

Vì đây là model Speech-to-Text (ASR) chuyên biệt, định dạng data file `.jsonl` của bạn chỉ yêu cầu 2 trường chính là `audio` & `text`. Không sử dụng `prompt` (hướng dẫn/chatbot) nhằm tránh làm sai lệch dữ liệu huấn luyện. 

**Lưu ý quan trọng**: Trường `text` bắt buộc phải có prefix quy định ngôn ngữ theo chuẩn của Qwen3-ASR: `language <NgônNgữ><asr_text><VănBản>`. (Nếu không rõ, dùng `language None`).

```jsonl
{"audio": "/path/to/wav/001.wav", "text": "language Vietnamese<asr_text>Khách hàng muốn vay tiền tín chấp trong tháng này."}
{"audio": "/path/to/wav/002.wav", "text": "language Vietnamese<asr_text>Thẻ tín dụng của mình tự nhiên bị khóa, giải quyết sao vậy?"}
{"audio": "/path/to/wav/003.wav", "text": "language None<asr_text>Đoạn âm thanh này tóm tắt về dự án AI."}
```
