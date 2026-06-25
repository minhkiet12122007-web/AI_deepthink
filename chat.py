import os
import torch
from gpt import GPT
from tokenizer import BPETokenizer

# ============================================================
# 1. Định nghĩa Class Điều Khiển Chat
# ============================================================


class ChatGPT:
    def __init__(self, model, tokenizer, device="cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate_stream(self, prompt, max_new_tokens=256, temperature=0.7, top_k=50):
        """
        Sinh văn bản dạng Stream chuẩn xác, không lo lỗi mismatch hình khối (shape)
        bằng cách xử lý mượt mà chuỗi token lũy tiến.
        """
        # Mã hóa chuỗi prompt đầu vào thành Token IDs
        input_ids = self.tokenizer.encode(prompt)
        idx = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        generated_tokens = []

        # Vòng lặp sinh từng Token một
        for _ in range(max_new_tokens):

            # Giới hạn context window để không vượt quá chiều dài tối đa của mô hình
            # Giới hạn context window dựa trên cấu hình max_seq_len truyền từ hệ thống hoặc mặc định là 64
            max_len = getattr(self.model, 'max_seq_len', 64)
            idx_cond = idx[:, -max_len:]

            # Gọi mô hình lấy logits
            outputs = self.model(idx_cond)

            # Hỗ trợ cả trường hợp mô hình trả về tuple (logits, kvs) hoặc chỉ logits
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs

            # Lấy Logits của duy nhất token cuối cùng tại bước này
            next_token_logits = logits[:, -1, :] / max(temperature, 1e-5)

            # Áp dụng Top-K lọc bớt các từ không liên quan
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(next_token_logits, min(
                    top_k, next_token_logits.size(-1)))
                next_token_logits[next_token_logits <
                                  v[:, [-1]]] = -float('Inf')

            # Biến đổi thành xác suất và lấy mẫu ngẫu nhiên (Sampling)
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Nối token mới sinh vào chuỗi lịch sử đầu vào
            idx = torch.cat((idx, next_token), dim=1)

            token_id = next_token.item()
            generated_tokens.append(token_id)

            # Nếu gặp Token kết thúc văn bản <EOS>, dừng sinh ngay lập tức
            if hasattr(self.tokenizer, 'eos_id') and token_id == self.tokenizer.eos_id:
                break
            if hasattr(self.tokenizer, 'token_to_id') and token_id == self.tokenizer.token_to_id.get(self.tokenizer.eos_token):
                break

            # Giải mã và in ngay từ vừa sinh lên màn hình
            word = self.tokenizer.decode([token_id])
            print(word, end=" ", flush=True)

        print()  # Xuống dòng khi kết thúc câu trả lời
        return self.tokenizer.decode(generated_tokens)


# ============================================================
# 2. Hàm Chạy Chính (Khởi tạo chatbot & Giao diện Terminal)
# ============================================================
if __name__ == "__main__":
    print("--- Đang khởi động ChatGPT Thu Nhỏ ---")

    # Xác định thiết bị chạy (Ưu tiên GPU nếu có, không thì chạy CPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị đang sử dụng: {device.upper()}")

    # Bước A: Khởi tạo lại Tokenizer và nạp bộ từ vựng (Vocab)
    tokenizer = BPETokenizer()
    if os.path.exists("data.txt"):
        with open("data.txt", "r", encoding="utf-8") as f:
            text = f.read()

        # [QUAN TRỌNG] Tái hiện thuật toán xử lý chuỗi ảo y hệt bên main.py lúc nạp vào bộ nhớ
        cac_cau = [c.strip() for c in text.split('.') if len(c.strip()) > 1]
        van_ban_da_xu_ly = ""
        for i in range(0, len(cac_cau) - 1, 2):
            van_ban_da_xu_ly += f"<user> {cac_cau[i]} <bot> {cac_cau[i+1]} "

        if len(van_ban_da_xu_ly) == 0:
            van_ban_da_xu_ly = text

        # Huấn luyện tokenizer dựa trên văn bản đã định hình cấu trúc ảo
        tokenizer.train(van_ban_da_xu_ly, vocab_size=1000)
    else:
        raise FileNotFoundError(
            "Không tìm thấy file 'data.txt' để khởi tạo bộ từ vựng!")

    # Bước B: Khởi tạo cấu hình cấu trúc mạng nơ-ron
    class Config:
        max_seq_len = 64  # Khớp với CONTEXT_LEN = 64 ở file main.py của bạn

    model_config = Config()

    # Sử dụng len(tokenizer.vocab) để tự động co dãn theo đúng kích thước thực tế
    model = GPT(
        vocab_size=len(tokenizer.vocab),
        max_seq_len=model_config.max_seq_len,
        num_layers=4,
        d_model=128,
        num_heads=4,
        dropout=0.1
    )
    # Gán config vào trong model để hàm generate_stream đọc được
    model.config = model_config

    # Bước C: Tải trọng số bộ não từ file checkpoint bạn đã train xong
    checkpoint_path = "checkpoints/final_model.pt"
    if os.path.exists(checkpoint_path):
        print(f"Đang nạp bộ não đã học từ: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)
        # Lấy đúng phần trọng số mô hình được bọc bên trong key "model_state_dict"
        model.load_state_dict(state_dict["model_state_dict"])
    else:
        print(f"Lỗi: Không tìm thấy file checkpoint '{checkpoint_path}'!")
        print("Vui lòng đảm bảo bạn đã chạy file main.py để train xong mô hình trước.")
        exit()

    # Bước D: Kích hoạt ứng dụng Chatbot
    bot = ChatGPT(model, tokenizer, device=device)

    print("\n=============================================================")
    print("🤖 CHATBOT GPT ĐÃ SẴN SÀNG!")
    print("Gõ 'exit' hoặc 'quit' để kết thúc cuộc trò chuyện.")
    print("=============================================================\n")

    while True:
        try:
            user_input = input("Bạn: ")

            # Kiểm tra nếu người dùng muốn thoát
            if user_input.strip().lower() in ['exit', 'quit']:
                print("Tạm biệt bạn! Hẹn gặp lại.")
                break

            # Bỏ qua nếu người dùng nhấn Enter mà không gõ gì
            if not user_input.strip():
                continue

            # Tiến hành sinh câu trả lời
            print("ChatGPT: ", end="")

            # Định hình prompt trước khi truyền
            prompt_chuan = f"<user> {user_input} <bot>"

            # ĐÃ FIX: Gọi hàm độc lập chuẩn xác, không lồng hàm bậy
            bot.generate_stream(
                prompt=prompt_chuan,
                max_new_tokens=64,
                temperature=0.3
            )

        except KeyboardInterrupt:
            print("\nĐã ngắt kết nối. Tạm biệt!")
            break
