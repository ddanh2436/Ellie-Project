# Nguồn dữ liệu

Cập nhật 2026-10-21. Ellie hiện chạy bằng model gốc (không fine-tune), nên các nguồn dưới đây chỉ dùng khi train.
Dữ liệu tải về nằm trong `raw/` (không chia sẻ lại). 2026-10-22: đã xoá các bộ không dùng để train (chillies, EmpatheticDialogues, Kaggle DailyDialog, SEADialogues, bkai); kết quả xử lý vẫn còn ở `empathy_chillies.txt`, `empathy_ed.txt`. Chỉ giữ `raw/threads/` (tự cào, không tải lại được). Script xử lý: [prepare_data.py](prepare_data.py), [empathy_data.py](empathy_data.py).

## Đang dùng hoặc đã xử lý

| Nguồn | License | Trạng thái | Ghi chú |
| --- | --- | --- | --- |
| `persona_data.txt` (tự viết) | Của bạn | Dùng, 359 hội thoại (gồm 61 đoạn Threads ở đợt 7) | Nháp do Claude viết, người dùng sửa tay. Đợt 6 (nháp Claude) người dùng đã duyệt 2026-10-21. 60 đoạn thuộc bộ đánh giá cố định (`eval_set.json`) không bao giờ vào train/val |
| [5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca](https://huggingface.co/datasets/5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca) | Apache-2.0 | Dùng, ~170–200 hội thoại | Dịch máy từ ChatAlpaca, giọng trợ lý: không gắn persona; chỉ giữ 2 cặp hỏi–đáp đầu, bỏ câu trả lời > 500 ký tự; tỷ lệ 1:1 số chữ trả lời với dữ liệu nhân vật. Đã lọc "mô hình ngôn ngữ" / "người mẫu ngôn ngữ" |
| [chillies/student-mental-health-counseling-vn](https://huggingface.co/datasets/chillies/student-mental-health-counseling-vn) | **Không ghi license** | Đã lọc -> `empathy_chillies.txt` (300), chưa đưa vào train | Người dùng chấp nhận rủi ro: chỉ dùng cá nhân, không chia sẻ lại. 750k hỏi–đáp một lượt dịch máy từ hội thoại trị liệu, giọng tôi–bạn. Lọc: chỉ câu mở đầu kể chuyện (bỏ câu đáp giữa hội thoại), bỏ chuyện người yêu/chia tay (mâu thuẫn vai), bỏ "trị liệu/chuyên gia", tự hại, lỗi dịch -> 3.651 đạt, lấy 300 |
| EmpatheticDialogues (Facebook, [bản gốc](https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz)) | CC BY-NC 4.0 | Đã dịch -> `empathy_ed.txt` (400). **Không dùng để train** | Chọn đều 32 cảm xúc, 4–8 lượt; bỏ chuyện người yêu/vợ chồng/con cái. Dịch bằng qwen3.5:4b sang em–anh. Đọc kiểm 50 mẫu (2026-10-21): 17 dùng được, 4 tạm, ~29 hỏng (sai đại từ ~14, sai nghĩa ~8, "my friend" -> "bạn gái của anh" 3, Ellie có đời sống riêng/bình thường hoá việc sai ~4). Câu đáp gốc nhạt, giọng sách vở. Chỉ dùng làm **kho tình huống** để nháp hội thoại nhân vật |
| Tin nhắn cặp đôi trên Threads (ảnh chụp màn hình, người dùng tự cào 2026-10-21, 3 đợt; gốc ở `raw/threads/`, prompt cào: `prompt_cao_threads.md`) | Nội dung người khác đăng công khai, **không license** | Đã chép cả 61 hội thoại vào persona_data.txt (đợt 7) | 189 mẫu, tên đã ẩn thành [TÊN]. Chỉ dùng cá nhân, không chia sẻ lại. 61 mẫu thành cặp anh–Ellie -> `threads_data.txt` (đợt 1: 11/50, đợt 2: 26/92, đợt 3: 24/47); 20 mẫu chỉ có lời anh -> `threads_openers.txt` (thử Ellie, không train); 108 bỏ. Lý do bỏ nhiều nhất ở đợt 2: bên nữ nhắn trước và không đáp lại lời anh (28), bên nữ xưng hô khác anh–em (19). Xử lý theo `CHUAN_HOA_DU_LIEU.md` |

## Đã xem, chưa dùng

| Nguồn | License | Đánh giá |
| --- | --- | --- |
| [Kaggle: Multi-turn Dialog Vietnamese](https://www.kaggle.com/datasets/iambestfeeder/multi-turn-dialog) | Không rõ (DailyDialog gốc: CC BY-NC-SA 4.0) | 13.118 hội thoại DailyDialog (chuyện đời thường) kèm bản dịch máy, dịch sai nhiều ("charge" -> "Điện thoại", "card" -> "danh thiếp"), đại từ lộn xộn. Nội dung tốt, bản dịch dở. Không dịch lại: qwen3.5:4b dịch ED chỉ ~40% dùng được. Bản tải về đã xoá 2026-10-22 (tải lại theo link nếu cần) |
| [Kaggle: Vietnamese QA ver2](https://www.kaggle.com/datasets/huhuyngun/vietnamese-chatbot-ver2) | CC0 | 110k hỏi–đáp kiến thức kiểu SQuAD ("X có quốc tịch gì?" -> "Đức"). Không hợp Ellie |
| [SEACrowd/SEADialogues](https://huggingface.co/datasets/SEACrowd/SEADialogues) | CC BY-SA 4.0 | 1.000 hội thoại tiếng Việt do LLM viết thẳng (GPT-4o mini, Gemini 1.5 Flash...), ~14 lượt. Đúng ngữ pháp, có bản xưng anh–em, nhưng chủ đề văn hóa (cưới hỏi, Tết) và giọng văn mẫu. Có thể làm dữ liệu tổng quát thay 5CD-AI. Bản tải về đã xoá 2026-10-22 (tải lại theo link nếu cần) |
| [bkai-foundation-models/vi-self-chat-sharegpt-format](https://huggingface.co/datasets/bkai-foundation-models/vi-self-chat-sharegpt-format) | Không ghi | 30k hội thoại nhiều lượt sinh thẳng bằng tiếng Việt (không qua dịch), giọng trợ lý tôi–bạn. Cùng vai trò 5CD-AI nhưng câu tự nhiên hơn bản dịch |
| [lamhieu/alpaca_multiturns_dialogue_vi](https://huggingface.co/datasets/lamhieu/alpaca_multiturns_dialogue_vi) | Chưa ghi rõ | Trùng ~99% với 5CD-AI |
| [lamhieu/alpaca_gpt4_dialogue_vi](https://huggingface.co/datasets/lamhieu/alpaca_gpt4_dialogue_vi) | MIT | Giọng trợ lý dịch máy, giống 5CD-AI |
| [ShenLab/MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) | MIT | Tiếng Anh, GPT-3.5 sinh; plan chỉ dùng để tham khảo |
| [Viet-Mistral/viet4all](https://huggingface.co/datasets/Viet-Mistral/viet4all) | Riêng ("other") | Phải đồng ý điều khoản + token; tác giả ghi chưa lọc an toàn |
| OpenSubtitles vi (OPUS) | Theo OPUS | Phụ đề phim: không tách người nói, nhiễu; các bài báo đánh giá là ồn |

Tìm kiếm 2026-10-21 (Kaggle, GitHub, Hugging Face, bài báo): **không có** bộ hội thoại tâm sự/đời thường tiếng Việt do người thật viết, được công bố công khai. Dữ liệu nhân vật tự viết vẫn là nguồn chính; mọi nguồn khác là dịch máy hoặc LLM sinh.
