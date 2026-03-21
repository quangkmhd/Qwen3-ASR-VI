import os
import glob
import pandas as pd
import json
from tqdm import tqdm

def convert_dataset(parquet_dir, output_dir, jsonl_name="train.jsonl", wav_dir_name="wav_files"):
    """
    Chuyển đổi dữ liệu từ các file Parquet (audio bytes) sang định dạng JSONL cho Qwen3-ASR.
    Xóa file Parquet sau khi xử lý xong để tiết kiệm bộ nhớ.
    """
    # 1. Tạo thư mục chứa file âm thanh sau khi trích xuất
    full_wav_dir = os.path.join(output_dir, wav_dir_name)
    os.makedirs(full_wav_dir, exist_ok=True)
    
    # 2. Tìm tất cả các file parquet
    parquet_files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not parquet_files:
        print(f"Không tìm thấy file parquet nào tại {parquet_dir}")
        return

    print(f"Tìm thấy {len(parquet_files)} file parquet.")
    
    metadata_path = os.path.join(output_dir, jsonl_name)
    total_samples = 0
    
    # 3. Mở file JSONL ở chế độ 'a' (append) để cho phép chạy tiếp nếu bị ngắt
    with open(metadata_path, 'a', encoding='utf-8') as f_out:
        # 4. Duyệt qua từng file parquet
        for pfile in tqdm(parquet_files, desc="Đang chuyển đổi parquet"):
            try:
                # Chỉ lấy các cột cần thiết
                df = pd.read_parquet(pfile, columns=['audio', 'audio_filename', 'text'])
                
                for idx, row in df.iterrows():
                    audio_data = row['audio']
                    filename = row['audio_filename']
                    transcription = row['text']
                    
                    # Trích xuất bytes âm thanh
                    if isinstance(audio_data, dict) and 'bytes' in audio_data:
                        wav_bytes = audio_data['bytes']
                    elif isinstance(audio_data, (bytes, bytearray)):
                        wav_bytes = audio_data
                    else:
                        continue
                        
                    # Lưu file wav ra đĩa
                    wav_path = os.path.join(full_wav_dir, filename)
                    with open(wav_path, 'wb') as f_wav:
                        f_wav.write(wav_bytes)
                        
                    # Tạo bản ghi cho JSONL
                    record = {
                        "audio": os.path.abspath(wav_path),
                        "text": transcription,
                        "prompt": "Hãy chuyển âm thanh sang văn bản."
                    }
                    
                    # Ghi trực tiếp vào file JSONL
                    f_out.write(json.dumps(record, ensure_ascii=False) + '\n')
                    total_samples += 1
                
                # Giải phóng RAM của DataFrame
                del df
                
                # 5. Xóa file parquet nguồn sau khi xử lý xong hoàn toàn file đó
                os.remove(pfile)
                
            except Exception as e:
                print(f"\n⚠️ Lỗi khi xử lý file {pfile}: {e}")
                # Không xóa file nếu có lỗi để có thể thử lại
                continue
            
    print(f"\n✅ Hoàn thành!")
    print(f"Manifest (JSONL) được cập nhật tại: {metadata_path}")
    print(f"Tổng số mẫu đã xử lý trong lượt này: {total_samples}")

if __name__ == "__main__":
    # Cấu hình đường dẫn
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PARQUET_DIR = os.path.join(BASE_DIR, "data")
    OUTPUT_DIR = BASE_DIR
    
    convert_dataset(PARQUET_DIR, OUTPUT_DIR)
