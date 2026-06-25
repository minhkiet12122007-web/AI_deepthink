import os
import re


def clean_sentence(text):
    return re.sub(r'\s+', ' ', text).strip()


def build_qa_dataset(input_path="data.txt", output_path="data_chat.txt"):
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Không tìm thấy file {input_path} gốc để phân tích dữ liệu!")

    with open(input_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Tách văn bản thành các câu dựa vào dấu chấm, hỏi, cảm thán
    sentences = [clean_sentence(s) for s in re.split(
        r'[.!?]', raw_text) if len(clean_sentence(s)) > 15]

    qa_pairs = []

    print(
        f"--- Đang phân tích {len(sentences)} câu từ dữ liệu gốc để sinh mẫu tư duy ---")

    for s in sentences:
        # Mẫu 1: Trích xuất trực tiếp thông tin
        if "năm" in s.lower():
            nam = re.search(r'năm\s+(\d+)', s, re.IGNORECASE)
            if nam:
                year = nam.group(1)
                qa_pairs.append((f"Vào năm {year} có sự kiện gì?", f"Vào {s}"))
                qa_pairs.append((f"Sự kiện gì xảy ra năm {year}?", f"{s}"))

        if "là" in s.lower():
            parts = s.split(" là ")
            if len(parts) == 2:
                subject, predicate = parts[0].strip(), parts[1].strip()
                qa_pairs.append((f"{subject} là ai?", f"{s}"))
                qa_pairs.append((f"Ai là {predicate}?", f"{s}"))

        # Mẫu 2: Ép học logic Có/Không (True/False Verification)
        qa_pairs.append((f"Có phải {s} không?", f"Đúng vậy, {s}"))

        # Mẫu hội thoại kể chuyện nguyên bản ngắn
        qa_pairs.append(
            (f"Hãy kể về thông tin liên quan đến: {s[:25]}...", f"{s}"))

    # Ghi toàn bộ dữ liệu mẫu cấu trúc đối thoại mới xuống file riêng biệt
    with open(output_path, "w", encoding="utf-8") as f:
        for question, answer in qa_pairs:
            f.write(f"Hỏi: {question}\nĐáp: {answer}\n\n")

    print(
        f"🎉 Đã sinh thành công {len(qa_pairs)} cặp Hỏi - Đáp logic lưu vào file '{output_path}'!")


if __name__ == "__main__":
    build_qa_dataset()
