# import pandas as pd
# from supabase import create_client, Client
# from datetime import datetime
# import os
# from typing import List, Dict

# # Cấu hình Supabase
# SUPABASE_URL = "https://mnbywpjlsjcsnflkevsc.supabase.co"  # Thay bằng URL Supabase của bạn
# SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Im1uYnl3cGpsc2pjc25mbGtldnNjIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NTMwNjA5MjYsImV4cCI6MjA2ODYzNjkyNn0.R7QjM-BROgMGpjt2MhYWDMypmV1yhRaA01AJLILry54"  # Thay bằng anon key của bạn
# TABLE_NAME = "labeled_comments"  # Thay bằng tên table của bạn

# def create_supabase_client() -> Client:
#     """Tạo Supabase client"""
#     return create_client(SUPABASE_URL, SUPABASE_KEY)

# def read_csv_file(csv_file_path: str) -> pd.DataFrame:
#     """Đọc file CSV và trả về DataFrame"""
#     try:
#         print(f"Đang đọc file CSV: {csv_file_path}")
#         df = pd.read_csv(csv_file_path)
#         print(f"Đã đọc {len(df)} records từ CSV")
#         return df
#     except FileNotFoundError:
#         raise Exception(f"Không tìm thấy file: {csv_file_path}")
#     except Exception as e:
#         raise Exception(f"Lỗi khi đọc CSV: {str(e)}")

# def prepare_data_for_supabase(df: pd.DataFrame) -> List[Dict]:
#     """Chuẩn bị dữ liệu cho Supabase"""
#     records = []
#     current_time = datetime.now().isoformat()
    
#     for _, row in df.iterrows():
#         record = {
#             "comment_text": str(row['comment_text']) if pd.notna(row['comment_text']) else "",
#             "sentiment_label": str(row['sentiment_label']) if pd.notna(row['sentiment_label']) else "",
#             "is_used_for_training": True,  # Tất cả dữ liệu cũ đều đã được training
#             "created_at": current_time
#         }
#         records.append(record)
    
#     print(f"Đã chuẩn bị {len(records)} records để upload")
#     return records

# def upload_to_supabase_batch(supabase: Client, records: List[Dict], batch_size: int = 1000) -> int:
#     """Upload dữ liệu lên Supabase theo batch"""
#     total_records = len(records)
#     total_inserted = 0
    
#     # Chia thành các batch
#     for i in range(0, total_records, batch_size):
#         batch = records[i:i + batch_size]
#         batch_num = (i // batch_size) + 1
#         total_batches = (total_records + batch_size - 1) // batch_size
        
#         print(f"Đang upload batch {batch_num}/{total_batches} ({len(batch)} records)...")
        
#         try:
#             result = supabase.table(TABLE_NAME).insert(batch).execute()
            
#             if result.data:
#                 total_inserted += len(batch)
#                 print(f"✅ Batch {batch_num} thành công! Đã upload {total_inserted}/{total_records} records")
#             else:
#                 print(f"❌ Batch {batch_num} thất bại!")
                
#         except Exception as e:
#             print(f"❌ Lỗi khi upload batch {batch_num}: {str(e)}")
#             raise e  
    
#     return total_inserted

# def upload_csv_to_supabase(csv_file_path: str, batch_size: int = 1000) -> None:
#     """Function chính để upload CSV lên Supabase"""
#     try:
#         # Kiểm tra file tồn tại
#         if not os.path.exists(csv_file_path):
#             raise Exception(f"File không tồn tại: {csv_file_path}")
        
#         # Tạo Supabase client
#         print("Đang kết nối đến Supabase...")
#         supabase = create_supabase_client()
        
#         # Đọc CSV
#         df = read_csv_file(csv_file_path)
        
#         # Kiểm tra các cột cần thiết
#         required_columns = ['comment_text', 'sentiment_label']
#         missing_columns = [col for col in required_columns if col not in df.columns]
#         if missing_columns:
#             raise Exception(f"CSV thiếu các cột: {missing_columns}")
        
#         # Chuẩn bị dữ liệu
#         records = prepare_data_for_supabase(df)
        
#         # Upload lên Supabase
#         print("Bắt đầu upload dữ liệu...")
#         total_inserted = upload_to_supabase_batch(supabase, records, batch_size)
        
#         print(f"🎉 Hoàn thành! Đã upload thành công {total_inserted} records lên Supabase!")
        
#     except Exception as e:
#         print(f"❌ Lỗi: {str(e)}")
#         raise e

# def main():
#     """Function main"""
#     try:
#         # Đường dẫn đến file CSV của bạn
#         csv_file_path = "./Dataset/Text_Emotion.csv"  # Thay đổi đường dẫn này
        
#         # Upload CSV lên Supabase
#         upload_csv_to_supabase(csv_file_path, batch_size=1000)
        
#     except Exception as e:
#         print(f"Quá trình upload thất bại: {str(e)}")

# if __name__ == "__main__":
#     main()