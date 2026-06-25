import numpy as np
import os
import csv
import re
import torch
from tokenizer import BPETokenizer
from gpt import GPT
from trainer import Trainer, TrainerConfig
from optimizer import Adam

# ============================================================
# 1. BỘ LỌC NGÔN TỪ LỊCH SỰ VÀ THÂN THIỆN
# ============================================================


def clean_and_polite(text):
    if not text:
        return ""
    text = str(text).strip()
    replacements = {
        r'\bmày\b': 'bạn', r'\btao\b': 'mình', r'\bme\b': 'mình', r'\byou\b': 'bạn',
        r'\bco\scrush\b': 'có thích', r'\bnghề\s+gì\b': 'làm nghề gì',
        r'\bba\s+bạn\b': 'bố bạn', r'\bhông\b': 'không', r'\bhết\s+hồn\b': 'bất ngờ'
    }
    processed = text.lower()
    for pattern, repl in replacements.items():
        processed = re.sub(pattern, repl, processed)
    if processed:
        processed = processed[0].upper() + processed[1:]
    return processed

# ============================================================
# 2. CƠ CHẾ RAG: TÌM KIẾM NGỮ CẢNH THEO THỜI GIAN THỰC
# ============================================================


class MiniRAG:
    def __init__(self, raw_text_file):
        self.documents = []
        if os.path.exists(raw_text_file):
            with open(raw_text_file, "r", encoding="utf-8") as f:
                text = f.read()
            # Băm nhỏ tài liệu data.txt cũ thành từng câu tri thức ngắn
            self.documents = [s.strip() for s in re.split(
                r'[.!?]', text) if len(s.strip()) > 10]

    def retrieve(self, query, top_k=2):
        if not self.documents:
            return ""
        # Thuật toán quét từ khóa tìm câu chứa thông tin khớp nhất với câu hỏi
        words = query.lower().split()
        scores = []
        for doc in self.documents:
            score = sum(1 for w in words if w in doc.lower())
            scores.append((score, doc))
        scores.sort(key=lambda x: x[0], reverse=True)

        # Gom các câu có độ liên quan cao nhất làm tài liệu mồi
        retrieved = [doc for score, doc in scores[:top_k] if score > 0]
        return " ".join(retrieved)

# ============================================================
# 3. TRỘN DỮ LIỆU ĐA NGUỒN CÓ ÉP FORM SUY NGHĨ (CHAIN-OF-THOUGHT)
# ============================================================


def merge_and_clean_datasets():
    output_file = "data_chat.txt"
    qa_pairs = []
    MAX_PAIRS = 7000  # Giữ an toàn bộ nhớ RAM không bao giờ đơ máy

    # A. Quét chatquestion.csv
    file_1 = "chatquestion.csv"
    if os.path.exists(file_1):
        with open(file_1, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(qa_pairs) >= MAX_PAIRS:
                    break
                if len(row) >= 3:
                    q, a = clean_and_polite(row[1]), clean_and_polite(row[2])
                    if q and a and len(q) > 3:
                        qa_pairs.append(
                            (q, "Suy nghĩ một chút rồi trả lời lịch sự.", a))

    # B. Quét vi-QA.csv
    file_2 = "vi-QA.csv"
    if os.path.exists(file_2) and len(qa_pairs) < MAX_PAIRS:
        with open(file_2, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(qa_pairs) >= MAX_PAIRS:
                    break
                if len(row) >= 2:
                    q, a = clean_and_polite(row[0]), clean_and_polite(row[1])
                    if q and a and len(q) > 3:
                        qa_pairs.append(
                            (q, "Tìm kiếm thông tin chính xác để phản hồi.", a))

    # Đóng gói dữ liệu cấu hình siêu trí tuệ
    with open(output_file, "w", encoding="utf-8") as f:
        for question, thought, answer in qa_pairs:
            # Ép mô hình học cấu trúc suy luận chuỗi tư duy (CoT) cực đỉnh
            f.write(
                f"Hỏi: {question}\n[Suy nghĩ: {thought}]\nĐáp: {answer}\n\n")
    print(
        f"🎉 Đã gộp và bọc cấu trúc tư duy CoT cho {len(qa_pairs)} cặp câu thành công!")


def build_dataset(text, seq_len):
    tokenizer = BPETokenizer()
    # Mở rộng không gian từ vựng lên hẳn 3000 từ
    tokenizer.train(text, vocab_size=3000)
    ids = tokenizer.encode(text)

    x, y = [], []
    for i in range(len(ids) - seq_len):
        x.append(ids[i:i + seq_len])
        y.append(ids[i + 1:i + seq_len + 1])
    return tokenizer, (np.array(x, dtype=np.int32), np.array(y, dtype=np.int32))

# ============================================================
# 4. TIẾN TRÌNH LUỒNG CHẠY CHÍNH ĐỈNH NÓC
# ============================================================


def main():
    print("=== Bước 1: Xử lý dữ liệu đa nguồn và cấu trúc chuỗi tư duy ===")
    merge_and_clean_datasets()

    with open("data_chat.txt", "r", encoding="utf-8") as f:
        du_lieu_chat = f.read()

    CONTEXT_LEN = 128  # Đảm bảo ôm trọn Prompt cấu trúc RAG phức tạp

    print("=== Bước 2: Huấn luyện bộ mã hóa Tokenizer xịn ===")
    tokenizer, (x_train, y_train) = build_dataset(du_lieu_chat, CONTEXT_LEN)

    print("=== Bước 3: Khởi tạo Bộ não siêu cấp 6 lớp - 8 đầu ===")
    model = GPT(vocab_size=len(tokenizer.vocab), max_seq_len=CONTEXT_LEN,
                num_layers=6, d_model=256, num_heads=8, dropout=0.1)
    model.max_seq_len = CONTEXT_LEN

    optimizer = Adam(model.parameters(), lr=3e-4)
    trainer = Trainer(model=model, optimizer=optimizer,
                      train_dataset=(x_train, y_train), val_dataset=(
                          x_train[:100], y_train[:100]),
                      config=TrainerConfig(max_steps=2000, batch_size=8, seq_len=CONTEXT_LEN))

    # Kích hoạt tiến trình luyện não
    trainer.fit()

    print("=== Bước 4: Khởi động Động cơ RAG Động thời gian thực ===")
    # Tự nạp dữ liệu Magnus Carlsen cũ vào bộ nhớ tìm kiếm
    rag_engine = MiniRAG("data.txt")

    from chat import ChatGPT
    bot = ChatGPT(model, tokenizer,
                  device="cuda" if torch.cuda.is_available() else "cpu")

    print("\n=============================================================")
    print("🤖 CHATBOT GPT PHIÊN BẢN KỊCH TRẦN (CÓ RAG & CHUỖI TƯ DUY RAG) SẴN SÀNG!")
    print("=============================================================\n")

    while True:
        try:
            user_input = input("Bạn: ")
            if user_input.strip().lower() in ['exit', 'quit']:
                break
            if not user_input.strip():
                continue

            # 🌟 ĐỈNH CAO: Tự động truy xuất tài liệu mồi thời gian thực từ data.txt cũ
            tai_lieu_moi = rag_engine.retrieve(user_input)

            # Khởi tạo chuỗi Prompt đỉnh cao ép mô hình đọc tài liệu mồi và tự suy nghĩ trước khi đáp
            if tai_lieu_moi:
                prompt_chuan = f"Tài liệu liên quan: {tai_lieu_moi}\nHỏi: {user_input}\n[Suy nghĩ:"
            else:
                prompt_chuan = f"Hỏi: {user_input}\n[Suy nghĩ: Phân tích câu hỏi để đáp chuẩn xác.]\nĐáp:"

            print("ChatGPT: ", end="")
            bot.generate_stream(prompt=prompt_chuan,
                                max_new_tokens=64, temperature=0.2)
            print()  # Xuống dòng cho câu chat kế tiếp

        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
