import pandas as pd
import csv
import os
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
    """Lấy toàn bộ dữ liệu mới từ Supabase (is_used_for_training = False)"""
    try:
        print("Đang truy vấn dữ liệu mới từ Supabase...")
        all_records = []
        offset = 0
        limit = 1000  # Kéo 1000 bản ghi mỗi lần để tránh timeout

        while True:
            result = supabase.table(TABLE_NAME)\
                .select("comment_text, sentiment_label, id")\
                .eq("is_used_for_training", False)\
                .range(offset, offset + limit - 1)\
                .execute()
            
            if not result.data:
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
    
    # Đảm bảo chỉ có 2 cột cần thiết
    df = df[['comment_text', 'sentiment_label']]
    
    # Debug: In kiểu dữ liệu của các cột
    print("🔍 Kiểu dữ liệu trước khi xử lý:")
    print(df.dtypes)
    
    # Ép kiểu thành chuỗi trước khi xử lý
    df['comment_text'] = df['comment_text'].astype(str).fillna('')
    df['sentiment_label'] = df['sentiment_label'].astype(str).fillna('')
    
    # Xử lý ký tự đặc biệt
    df['comment_text'] = df['comment_text'].str.replace(',', ';').str.replace('\n', ' ')
    df['sentiment_label'] = df['sentiment_label'].str.replace(',', ';').str.replace('\n', ' ')
    
    # Debug: In vài dòng dữ liệu để kiểm tra
    print("🔍 Dữ liệu mẫu sau khi xử lý:")
    print(df.head(5))
    
    print(f"Đã tạo DataFrame với {len(df)} records")
    return df

def ensure_newline_at_end(file_path: str) -> None:
    """Đảm bảo file kết thúc bằng một dòng mới"""
    if not os.path.exists(file_path):
        return  # File chưa tồn tại, không cần kiểm tra
    
    with open(file_path, 'rb+') as f:
        f.seek(-1, os.SEEK_END)  # Di chuyển đến ký tự cuối cùng
        last_char = f.read(1)    # Đọc ký tự cuối
        if last_char != b'\n':   # Nếu không phải dòng mới
            f.write(b'\n')        # Thêm dòng mới

def append_to_csv(df: pd.DataFrame, csv_file_path: str) -> None:
    """Append DataFrame vào file CSV hiện có, đảm bảo thêm dòng mới"""
    try:
        # Tạo thư mục nếu chưa tồn tại
        os.makedirs(os.path.dirname(csv_file_path), exist_ok=True)
        
        # Đảm bảo file kết thúc bằng dòng mới
        ensure_newline_at_end(csv_file_path)
        
        # Kiểm tra file có tồn tại không
        if os.path.exists(csv_file_path):
            # Đọc file hiện có để kiểm tra structure
            existing_df = pd.read_csv(csv_file_path, quoting=csv.QUOTE_ALL, encoding='utf-8')
            print(f"📄 File hiện có: {len(existing_df)} records")
            
            # Kiểm tra cột có khớp không
            if list(existing_df.columns) != list(df.columns):
                print(f"⚠️ Cảnh báo: Cột không khớp!")
                print(f"File hiện có: {list(existing_df.columns)}")
                print(f"Dữ liệu mới: {list(df.columns)}")
            
            # Append vào file hiện có với quoting
            df.to_csv(csv_file_path, 
                      mode='a', 
                      header=False, 
                      index=False, 
                      encoding='utf-8', 
                      quoting=csv.QUOTE_ALL, 
                      escapechar='\\')
            print(f"✅ Đã bổ sung {len(df)} records vào file hiện có: {csv_file_path}")
            print(f"📊 Tổng cộng: {len(existing_df) + len(df)} records")
            
        else:
            # File chưa tồn tại, tạo mới với header
            df.to_csv(csv_file_path, 
                      index=False, 
                      encoding='utf-8', 
                      quoting=csv.QUOTE_ALL, 
                      escapechar='\\')
            print(f"✅ Đã tạo file mới với {len(df)} records: {csv_file_path}")
        
    except Exception as e:
        print(f"❌ Lỗi khi lưu file CSV: {str(e)}")
        raise e

def update_training_status(supabase: Client, records: List[Dict]) -> None:
    """Cập nhật trạng thái is_used_for_training = True cho tất cả records đã export"""
    if not records:
        return
    
    try:
        print("Đang cập nhật trạng thái training cho dữ liệu đã export...")
        
        # Tạo danh sách ID từ records
        ids_to_update = [record['id'] for record in records if 'id' in record]
        
        if not ids_to_update:
            print("⚠️ Không tìm thấy ID nào để cập nhật!")
            return
        
        # Cập nhật tất cả ID trong một lần
        result = supabase.table(TABLE_NAME)\
            .update({"is_used_for_training": True})\
            .in_("id", ids_to_update)\
            .execute()
        
        if result.data:
            print(f"✅ Đã cập nhật {len(ids_to_update)} records")
        else:
            print("⚠️ Không có bản ghi nào được cập nhật!")
        
        print(f"🎉 Hoàn thành cập nhật trạng thái cho {len(ids_to_update)} records!")
        
    except Exception as e:
        print(f"❌ Lỗi khi cập nhật trạng thái: {str(e)}")
        # Không raise exception để tránh làm gián đoạn nếu file CSV đã lưu thành công

def append_new_data_to_csv(csv_file_path: str, update_status: bool = True) -> None:
    """Function chính để append dữ liệu mới từ Supabase vào CSV hiện có"""
    try:
        # Tạo Supabase client
        print("Đang kết nối đến Supabase...")
        supabase = create_supabase_client()
        
        # Lấy dữ liệu mới
        records = fetch_new_data_from_supabase(supabase)
        
        if not records:
            print("🤷‍♂️ Không có dữ liệu mới để append!")
            return
        
        # Chuyển đổi thành DataFrame
        df = convert_to_dataframe(records)
        
        # Append vào CSV hiện có
        append_to_csv(df, csv_file_path)
        
        # Cập nhật trạng thái training (tùy chọn)
        if update_status:
            update_training_status(supabase, records)
        
        print(f"🎉 Hoàn thành! Đã append {len(df)} records mới vào file CSV hiện có!")
        
    except Exception as e:
        print(f"❌ Lỗi: {str(e)}")
        raise e

def main():
    """Function main"""
    try:
        # Đường dẫn đến file CSV hiện có
        csv_file_path = "./Dataset/Text_Emotion.csv"
        
        print(f"📁 File target: {csv_file_path}")
        
        # Append dữ liệu mới vào file hiện có
        append_new_data_to_csv(
            csv_file_path=csv_file_path, 
            update_status=True
        )
        
    except Exception as e:
        print(f"Quá trình append thất bại: {str(e)}")

if __name__ == "__main__":
    main()