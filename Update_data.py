import pandas as pd
import csv
import os
import re
from supabase import create_client, Client
from datetime import datetime
from typing import List, Dict

# Cấu hình Supabase
SUPABASE_URL = "https://ivudxauceczedsybofbv.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Iml2dWR4YXVjZWN6ZWRzeWJvZmJ2Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3NTA1ODExMzYsImV4cCI6MjA2NjE1NzEzNn0.J77a6NN7rP69nRTQvnD3nDucRXWMPSe1BDX__MJ2I6Q"
TABLE_NAME = "labeled_comments"

def create_supabase_client() -> Client:
    """Tạo Supabase client"""
    return create_client(SUPABASE_URL, SUPABASE_KEY)

def fetch_new_data_from_supabase(supabase: Client) -> List[Dict]:
    """Lấy toàn bộ dữ liệu mới từ Supabase (is_used_for_training = False) theo batch 5000"""
    try:
        print("Đang truy vấn dữ liệu mới từ Supabase...")
        all_records = []
        offset = 0
        limit = 5000  # 🔥 lấy 5000 bản ghi mỗi lần

        while True:
            result = (
                supabase.table(TABLE_NAME)
                .select("comment_text, sentiment_label, id")
                .eq("is_used_for_training", False)
                .range(offset, offset + limit - 1)
                .execute()
            )

            if not getattr(result, "data", None):
                break

            all_records.extend(result.data)
            offset += limit
            print(f"🔄 Đã lấy {len(all_records)} records...")

        if all_records:
            print(f"✅ Đã tìm thấy {len(all_records)} records mới")
            return all_records
        else:
            print("🤷‍♂️ Không có dữ liệu mới nào")
            return []

    except Exception as e:
        print(f"❌ Lỗi khi truy vấn dữ liệu: {str(e)}")
        raise e

def convert_to_dataframe(records: List[Dict]) -> pd.DataFrame:
    """Chuyển đổi dữ liệu thành DataFrame"""
    if not records:
        return pd.DataFrame(columns=['comment_text', 'sentiment_label'])

    df = pd.DataFrame(records)
    df = df[['comment_text', 'sentiment_label']]

    print("🔍 Kiểu dữ liệu trước khi xử lý:")
    print(df.dtypes)

    df['comment_text'] = df['comment_text'].astype(str).fillna('')
    df['sentiment_label'] = df['sentiment_label'].astype(str).fillna('')

    # Xử lý ký tự đặc biệt
    df['comment_text'] = df['comment_text'].str.replace(',', ';').str.replace('\n', ' ', regex=False)
    df['sentiment_label'] = df['sentiment_label'].str.replace(',', ';').str.replace('\n', ' ', regex=False)

    print("🔍 Dữ liệu mẫu sau khi xử lý:")
    print(df.head(5))

    print(f"Đã tạo DataFrame với {len(df)} records")
    return df

def get_next_csv_path(base_file_path: str) -> str:
    """
    Sinh đường dẫn file CSV kế tiếp theo quy tắc:
    - Nếu chưa có file base (vd: Text_Emotion.csv) và chưa có file hậu tố: tạo file base.
    - Nếu đã có base: tạo _1 (vd: Text_Emotion_1.csv).
    - Nếu đã có các file _k: tạo _{k+1}.
    """
    base_dir = os.path.dirname(base_file_path)
    base_dir = base_dir if base_dir else "."
    base_name = os.path.basename(base_file_path)
    stem, ext = os.path.splitext(base_name)

    # Liệt kê các file cùng thư mục, cùng stem, cùng ext
    try:
        names = os.listdir(base_dir)
    except FileNotFoundError:
        os.makedirs(base_dir, exist_ok=True)
        names = []

    pattern = re.compile(rf"^{re.escape(stem)}(?:_(\d+))?{re.escape(ext)}$")
    max_suffix = -1
    has_base = False

    for fname in names:
        m = pattern.match(fname)
        if m:
            if m.group(1) is None:
                # File base tồn tại (không có hậu tố)
                has_base = True
            else:
                max_suffix = max(max_suffix, int(m.group(1)))

    if not has_base and max_suffix == -1:
        # Chưa có gì: tạo file base
        next_name = f"{stem}{ext}"
    else:
        # Đã có base hoặc đã có hậu tố: tạo hậu tố kế tiếp
        next_suffix = max_suffix + 1 if max_suffix >= 0 else 1
        next_name = f"{stem}_{next_suffix}{ext}"

    next_path = os.path.join(base_dir, next_name)
    print(f"🧾 File đầu ra kế tiếp: {next_path}")
    return next_path

def save_df_to_new_csv(df: pd.DataFrame, base_csv_path: str) -> str:
    """Lưu DataFrame vào một file CSV mới với tên tăng dần; trả về đường dẫn file đã lưu."""
    try:
        os.makedirs(os.path.dirname(base_csv_path), exist_ok=True)
        target_path = get_next_csv_path(base_csv_path)

        # Ghi file mới với header
        df.to_csv(
            target_path,
            index=False,
            encoding='utf-8',
            quoting=csv.QUOTE_ALL,
            escapechar='\\'
        )
        print(f"✅ Đã tạo file mới với {len(df)} records: {target_path}")
        return target_path
    except Exception as e:
        print(f"❌ Lỗi khi lưu file CSV: {str(e)}")
        raise e

def update_training_status(supabase: Client, records: List[Dict], batch_size: int = 5000) -> None:
    """
    Cập nhật trạng thái is_used_for_training = True cho tất cả records đã export, theo batch 5000.
    Lưu ý: nếu RLS bật và bạn dùng anon key, cần policy UPDATE phù hợp, hoặc dùng service_role key ở server-side.
    """
    if not records:
        print("⚠️ Không có records để cập nhật.")
        return

    try:
        print("Đang cập nhật trạng thái training cho dữ liệu đã export...")
        ids_to_update = [record['id'] for record in records if 'id' in record]

        if not ids_to_update:
            print("⚠️ Không tìm thấy ID nào để cập nhật!")
            return

        updated_total = 0
        for i in range(0, len(ids_to_update), batch_size):
            batch_ids = ids_to_update[i:i+batch_size]
            # yêu cầu trả về representation để đếm số cập nhật
            result = (
                supabase.table(TABLE_NAME)
                .update({"is_used_for_training": True})
                .in_("id", batch_ids)
                .select("id,is_used_for_training")
                .execute()
            )

            updated = len(result.data) if getattr(result, "data", None) else 0
            updated_total += updated
            print(f"✅ Batch {i//batch_size+1}: cập nhật {updated}/{len(batch_ids)}")

        print(f"🎉 Hoàn thành cập nhật trạng thái cho {updated_total}/{len(ids_to_update)} records!")

    except Exception as e:
        print(f"❌ Lỗi khi cập nhật trạng thái: {str(e)}")
        # Không raise để tránh gián đoạn nếu file CSV đã lưu thành công

def export_new_data_to_new_csv(base_csv_path: str, update_status: bool = True) -> None:
    """
    Luồng chính mới:
    - Lấy dữ liệu mới từ Supabase
    - Chuyển sang DataFrame
    - Lưu vào MỘT FILE CSV MỚI (tên tăng dần)
    - (Tuỳ chọn) Cập nhật is_used_for_training = True theo batch 5000
    """
    try:
        print("Đang kết nối đến Supabase...")
        supabase = create_supabase_client()

        records = fetch_new_data_from_supabase(supabase)
        if not records:
            print("🤷‍♂️ Không có dữ liệu mới để export!")
            return

        df = convert_to_dataframe(records)
        saved_path = save_df_to_new_csv(df, base_csv_path)

        if update_status:
            update_training_status(supabase, records, batch_size=5000)

        print(f"🎉 Hoàn thành! Đã lưu {len(df)} records vào file mới: {saved_path}")

    except Exception as e:
        print(f"❌ Lỗi: {str(e)}")
        raise e

def main():
    """Function main"""
    try:
        # File gốc (không hậu tố). Hệ thống sẽ tạo Text_Emotion.csv nếu chưa có;
        # nếu đã có thì tạo Text_Emotion_1.csv, rồi _2, _3, ...
        base_csv_path = "./Dataset/Text_Emotion.csv"
        print(f"📁 Base file: {base_csv_path}")

        export_new_data_to_new_csv(
            base_csv_path=base_csv_path,
            update_status=True
        )

    except Exception as e:
        print(f"Quá trình export thất bại: {str(e)}")

if __name__ == "__main__":
    main()
