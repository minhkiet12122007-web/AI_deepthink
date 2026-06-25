import csv
import os
import re


def clean_and_polite(text):
    if not text:
        return ""
    text = str(text).strip()

    # Tạo từ điển chuyển đổi từ ngữ suồng sã sang thân thiện, lịch sự
    replacements = {
        r'\bmày\b': 'bạn',
        r'\btao\b': 'mình',
        r'\bme\b': 'mình',
        r'\byou\b': 'bạn',
        r'\bco\scrush\b': 'có thích',
        r'\bnghề\s+gì\b': 'làm nghề gì',
        r'\bba\s+bạn\b': 'bố bạn',
        r'\bhông\b': 'không',
        r'\bhết\s+hồn\b': 'bất ngờ',
        r'\bđá\s+banh\b': 'đá bóng',
    }

    # Chuyển về viết thường để lọc không sót, sau đó thay thế chuỗi chuẩn
    processed = text.lower()
    for pattern, repl in replacements.items():
        processed = re.sub(pattern, repl, processed)

    # Viết hoa chữ cái đầu tiên cho câu văn lịch sự
    if processed:
        processed = processed[0].upper() + processed[1:]
    return processed


def merge_and_clean_datasets():
    output_file = "data_chat.txt"
    qa_pairs = []

    # 1. Xử lý file chatquestion.csv
    file_1 = "chatquestion.csv"
    if os.path.exists(file_1):
        print(f"--- Đang đọc và lọc từ ngữ file: {file_1} ---")
        with open(file_1, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None)  # Bỏ qua dòng tiêu đề đầu tiên
            for row in reader:
                if len(row) >= 3:
                    # Cột 1 là user_a (Hỏi), Cột 2 là user_b (Đáp)
                    q = clean_and_polite(row[1])
                    a = clean_and_polite(row[2])
                    if q and a and len(q) > 3 and len(a) > 1:
                        qa_pairs.append((q, a))

    # 2. Xử lý file vi-QA.csv
    file_2 = "vi-QA.csv"
    if os.path.exists(file_2):
        print(f"--- Đang đọc và lọc từ ngữ file: {file_2} ---")
        with open(file_2, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None)  # Bỏ qua dòng tiêu đề đầu tiên
            for row in reader:
                if len(row) >= 2:
                    q = clean_and_polite(row[0])
                    a = clean_and_polite(row[1])
                    if q and a and len(q) > 3 and len(a) > 1:
                        qa_pairs.append((q, a))

    # 3. Ghi dữ liệu sạch ra file text để mang đi train
    if qa_pairs:
        with open(output_file, "w", encoding="utf-8") as f:
            for question, answer in qa_pairs:
                f.write(f"Hỏi: {question}\nĐáp: {answer}\n\n")
        print(
            f"🎉 Thành công! Đã lọc sạch và gộp {len(qa_pairs)} cặp câu thân thiện vào '{output_file}'!")
    else:
        print("🚨 Lỗi: Không tìm thấy dữ liệu hợp lệ từ các file CSV của bạn.")


if __name__ == "__main__":
    merge_and_clean_datasets()
