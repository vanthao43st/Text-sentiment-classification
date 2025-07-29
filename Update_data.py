import pandas as pd
from supabase import create_client, Client
from datetime import datetime
import os
from typing import List, Dict

# Cấu hình Supabase
SUPABASE_URL = "https://mnbywpjlsjcsnflkevsc.supabase.co"  # Thay bằng URL Supabase của bạn
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Im1uYnl3cGpsc2pjc25mbGtldnNjIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NTMwNjA5MjYsImV4cCI6MjA2ODYzNjkyNn0.R7QjM-BROgMGpjt2MhYWDMypmV1yhRaA01AJLILry54"  # Thay bằng anon key của bạn
TABLE_NAME = "labeled_comments"  # Thay bằng tên table của bạn

def create_supabase_client() -> Client:
    """Tạo Supabase client"""
    return create_client(SUPABASE_URL, SUPABASE_KEY)

def fetch_new_data_from_supabase(supabase: Client) -> List[Dict]:
    """Lấy dữ liệu mới từ Supabase (is_used_for_training = False)"""
    try:
        print("Đang truy vấn dữ liệu mới từ Supabase...")
        
        # Truy vấn dữ liệu với điều kiện is_used_for_training = False
        result = supabase.table(TABLE_NAME)\
            .select("comment_text, sentiment_label")\
            .eq("is_used_for_training", False)\
            .execute()
        
        if result.data:
            print(f"Đã tìm thấy {len(result.data)} records mới")
            return result.data
        else:
            print("Không có dữ liệu mới nào")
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
    
    # Xử lý dữ liệu null
    df['comment_text'] = df['comment_text'].fillna('')
    df['sentiment_label'] = df['sentiment_label'].fillna('')
    
    print(f"Đã tạo DataFrame với {len(df)} records")
    return df

def append_to_csv(df: pd.DataFrame, csv_file_path: str) -> None:
    """Append DataFrame vào file CSV hiện có"""
    try:
        # Tạo thư mục nếu chưa tồn tại
        os.makedirs(os.path.dirname(csv_file_path), exist_ok=True)
        
        # Kiểm tra file có tồn tại không
        if os.path.exists(csv_file_path):
            # Đọc file hiện có để kiểm tra structure
            existing_df = pd.read_csv(csv_file_path)
            print(f"📄 File hiện có: {len(existing_df)} records")
            
            # Kiểm tra cột có khớp không
            if list(existing_df.columns) != list(df.columns):
                print(f"⚠️ Cảnh báo: Cột không khớp!")
                print(f"File hiện có: {list(existing_df.columns)}")
                print(f"Dữ liệu mới: {list(df.columns)}")
            
            # Append vào file hiện có (mode='a', header=False)
            df.to_csv(csv_file_path, mode='a', header=False, index=False, encoding='utf-8')
            print(f"✅ Đã bổ sung {len(df)} records vào file hiện có: {csv_file_path}")
            print(f"📊 Tổng cộng: {len(existing_df) + len(df)} records")
            
        else:
            # File chưa tồn tại, tạo mới với header
            df.to_csv(csv_file_path, index=False, encoding='utf-8')
            print(f"✅ Đã tạo file mới với {len(df)} records: {csv_file_path}")
        
    except Exception as e:
        print(f"❌ Lỗi khi lưu file CSV: {str(e)}")
        raise e

def update_training_status(supabase: Client, records: List[Dict]) -> None:
    """Cập nhật trạng thái is_used_for_training = True cho các records đã export"""
    if not records:
        return
    
    try:
        print("Đang cập nhật trạng thái training cho dữ liệu đã export...")
        
        # Lấy tất cả records để có ID
        all_records = supabase.table(TABLE_NAME)\
            .select("id, comment_text, sentiment_label")\
            .eq("is_used_for_training", False)\
            .execute()
        
        if all_records.data:
            # Tạo danh sách ID để update
            ids_to_update = [record['id'] for record in all_records.data]
            
            # Update theo batch để tránh timeout
            batch_size = 1000
            total_updated = 0
            
            for i in range(0, len(ids_to_update), batch_size):
                batch_ids = ids_to_update[i:i + batch_size]
                
                # Update is_used_for_training = True
                result = supabase.table(TABLE_NAME)\
                    .update({"is_used_for_training": True})\
                    .in_("id", batch_ids)\
                    .execute()
                
                if result.data:
                    total_updated += len(batch_ids)
                    print(f"✅ Đã cập nhật {total_updated}/{len(ids_to_update)} records")
            
            print(f"🎉 Hoàn thành cập nhật trạng thái cho {total_updated} records!")
        
    except Exception as e:
        print(f"❌ Lỗi khi cập nhật trạng thái: {str(e)}")
        # Không raise exception ở đây vì file CSV đã được tạo thành công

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
        # Đường dẫn đến file CSV hiện có của bạn
        csv_file_path = "./Dataset/Text_Emotion.csv"  # Sử dụng file CSV cũ
        
        print(f"📁 File target: {csv_file_path}")
        
        # Append dữ liệu mới vào file hiện có
        append_new_data_to_csv(
            csv_file_path=csv_file_path, 
            update_status=True  # Set False nếu không muốn cập nhật trạng thái
        )
        
    except Exception as e:
        print(f"Quá trình append thất bại: {str(e)}")

if __name__ == "__main__":
    main()