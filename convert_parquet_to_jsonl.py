import os
import glob
import pandas as pd
import json

def main():
    data_dir = "/home/quangnhvn34/dev/me/ASR/Qwen3-ASR/data/dolly-audio-1000h-vietnamese/data"
    output_jsonl = "/home/quangnhvn34/dev/me/ASR/Qwen3-ASR/data/dolly-audio-1000h-vietnamese/train.jsonl"
    audio_output_dir = os.path.join(data_dir, "audios")
    
    os.makedirs(audio_output_dir, exist_ok=True)
    
    parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    print(f"Found {len(parquet_files)} parquet files to convert.")
    
    # We will append to train.jsonl
    with open(output_jsonl, "a", encoding="utf-8") as out_f:
        for p_file in parquet_files:
            print(f"Processing {p_file}...")
            # Load parquet
            try:
                df = pd.read_parquet(p_file)
            except Exception as e:
                print(f"Error reading {p_file}: {e}")
                continue
                
            for idx, row in df.iterrows():
                audio_filename = row.get('audio_filename', f"audio_{idx}.wav")
                text = row.get('text', "")
                audio_data = row.get('audio', {})
                if isinstance(audio_data, dict) and 'bytes' in audio_data:
                    audio_bytes = audio_data['bytes']
                else:
                    audio_bytes = audio_data
                
                # Save audio to disk
                audio_path = os.path.join(audio_output_dir, audio_filename)
                with open(audio_path, "wb") as f_audio:
                    f_audio.write(audio_bytes)
                
                # Write to jsonl
                entry = {
                    "audio": audio_path,
                    "text": text
                }
                out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                
            # After finishing processing, delete the parquet file
            print(f"Finished {p_file}. Deleting to save space.")
            try:
                os.remove(p_file)
            except Exception as e:
                print(f"Failed to delete {p_file}: {e}")

if __name__ == "__main__":
    main()
