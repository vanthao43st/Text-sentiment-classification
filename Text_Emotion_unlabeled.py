import os
import pandas as pd

# === CHỈNH TÊN FILE GỐC Ở ĐÂY ===
input_path = "./Dataset/Text_Emotion_2.csv"

def strip_labels(input_path: str):
    # Tách tên file và folder
    folder, fname = os.path.split(input_path)
    name, ext = os.path.splitext(fname)

    # Tạo tên file output
    output_fname = f"{name}_unlabeled{ext}"
    output_path = os.path.join(folder, output_fname)

    # Đọc file
    df = pd.read_csv(input_path)
    if "comment_text" not in df.columns:
        raise ValueError("CSV must contain 'comment_text' column")

    # Chỉ giữ cột comment_text
    df2 = df[["comment_text"]].copy()

    # Lưu file mới
    df2.to_csv(output_path, index=False, encoding="utf-8", quoting=1)  # quoting=1 => QUOTE_ALL
    print(f"✅ Saved unlabeled file: {output_path}")

if __name__ == "__main__":
    if not os.path.exists(input_path):
        print(f"❌ File {input_path} không tồn tại.")
    else:
        strip_labels(input_path)
