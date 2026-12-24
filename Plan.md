# Chatbot đồng hành tiếng Việt — Hướng dẫn xây dựng

Oct 14, 2026

## 1. Mục tiêu và phạm vi

Dự án xây một chatbot tiếng Việt để trò chuyện, tâm sự hằng ngày, với **một nhân vật do chính bạn thiết kế** (tên, tính cách, cách nói chuyện). Bot chạy trên mô hình mở đã huấn luyện sẵn, được tinh chỉnh bằng QLoRA trên GPU miễn phí của Kaggle, có bộ nhớ dài hạn và lớp an toàn.

Khác biệt so với hướng character-level trong video gốc:

| Tiêu chí | Hướng cũ (nanoGPT char-level) | Hướng mới (LLM có sẵn + QLoRA) |
| --- | --- | --- |
| Hiểu ngôn ngữ | Học từ đầu, chỉ bắt chước bề mặt | Đã biết tiếng Việt, chỉ học thêm phong cách |
| Dữ liệu cần | Vài MB chat của một người | Vài trăm đến vài nghìn cặp hội thoại |
| Trả lời đúng ý | Gần như không | Có |
| Rủi ro học vẹt | Rất cao (loss 0.07 là dấu hiệu) | Kiểm soát được bằng validation và LoRA rank |
| Phần cứng | GPU cá nhân chạy qua đêm | Kaggle T4, khoảng 1–3 giờ mỗi lần train |

**Ngoài phạm vi:** bot không mô phỏng bất kỳ người thật nào, không dùng tin nhắn hay dữ liệu cá nhân của người khác, và không đóng vai chuyên gia tâm lý.

## 2. Kiến trúc tổng thể

Hệ thống có hai phần: huấn luyện trên Kaggle (chỉ chạy lại khi bạn đổi dữ liệu) và vòng chat chạy hằng ngày trên laptop.

&#91;embedded content: kiến trúc · 4 bước huấn luyện, 5 bước mỗi tin nhắn\]

Mọi tin nhắn đều qua lớp an toàn trước khi tới mô hình. Tin nhắn có dấu hiệu khủng hoảng không bao giờ được để mô hình tự trả lời.

## 3. Chọn mô hình nền

Bản đầu dùng **Qwen3-4B-Instruct-2507 + QLoRA 4-bit**. Mô hình này chỉ có text, license Apache-2.0 và chạy QLoRA ổn định trên T4. Qwen3.5 để dành cho vòng so sánh ở tuần 3, vì [Unsloth không khuyến nghị QLoRA 4-bit cho dòng Qwen3.5](https://unsloth.ai/docs/models/qwen3.5/fine-tune) do sai khác lượng tử hóa lớn hơn bình thường.

| Checkpoint để train | Cỡ | Vai trò | Cách fine-tune |
| --- | --- | --- | --- |
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (bản Unsloth: `unsloth/Qwen3-4B-Instruct-2507`) | 4B | Mô hình chính | QLoRA 4-bit |
| [unsloth/Qwen3.5-4B](https://unsloth.ai/docs/models/qwen3.5/fine-tune) | 4B | So sánh nếu còn thời gian | LoRA 16-bit (`load_in_4bit=False`), khoảng 10 GB VRAM theo Unsloth. Cần transformers v5; kernel biên dịch lâu trên T4. T4 không hỗ trợ bf16, nên phải đo VRAM và tốc độ thực tế |
| [arcee-ai/Arcee-VyLinh](https://huggingface.co/arcee-ai/Arcee-VyLinh) | 3B | Mốc so sánh tiếng Việt | Không fine-tune; Qwen2.5-3B được tinh chỉnh SFT + DPO cho tiếng Việt |

**Train và chạy là hai bản khác nhau.** Repo GGUF (ví dụ `unsloth/Qwen3.5-4B-GGUF`) chỉ dùng để chạy local, không dùng làm đầu vào cho fine-tune bằng Transformers. File GGUF là thứ bạn tự xuất ra ở cuối quy trình (mục 11).

**GPU trên Kaggle:**

- Chỉ dùng **T4 x2**. P100 không còn dùng được: [Google Cloud ngừng hỗ trợ P100 từ 15/9/2026](https://docs.cloud.google.com/compute/docs/eol/p100-eos), và Kaggle chạy trên hạ tầng này.
- T4 x2 là hai card 16 GB riêng biệt, không phải một card 32 GB. Code mặc định chỉ dùng một card, nên hãy ước lượng thời gian train theo một T4.
- Một phiên tối đa 12 giờ. Quota tuần thường được báo khoảng 30 giờ, nhưng [không có trong tài liệu chính thức](https://gpuperhour.com/blog/free-cloud-gpus-and-credits); hãy xem con số thật trong phần cài đặt tài khoản.

## 4. Nguồn dữ liệu trên Hugging Face

Bộ dữ liệu cuối nên gồm ba phần: hội thoại tiếng Việt nhiều lượt để giữ khả năng nói chuyện tự nhiên, hội thoại đồng cảm để học cách lắng nghe, và vài trăm đoạn do bạn tự viết để tạo giọng riêng cho nhân vật (mục 5). Trước khi dùng, hãy mở dataset card để kiểm tra license; một số bộ chưa ghi rõ.

| Dataset | Ngôn ngữ | Quy mô | Dùng để | Lưu ý |
| --- | --- | --- | --- | --- |
| [5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca](https://huggingface.co/datasets/5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca) | Việt, Anh | 10K–100K | Nền hội thoại nhiều lượt | Apache-2.0; file `vi_chatalpaca_cleaned.json` khoảng 69 MB |
| [lamhieu/alpaca\_multiturns\_dialogue\_vi](https://huggingface.co/datasets/lamhieu/alpaca_multiturns_dialogue_vi) | Việt | 10K–100K | Bổ sung hội thoại nhiều lượt | Có sẵn parquet |
| [lamhieu/alpaca\_gpt4\_dialogue\_vi](https://huggingface.co/datasets/lamhieu/alpaca_gpt4_dialogue_vi) | Việt | 10K–100K | Hỏi đáp tổng quát | Dịch máy từ Alpaca-GPT4; văn phong hơi “trợ lý” |
| [Viet-Mistral/viet4all](https://huggingface.co/datasets/Viet-Mistral/viet4all) | Việt | 25K+ | Đa dạng chủ đề | Cần đồng ý điều khoản mới tải được; tác giả ghi rõ chưa lọc an toàn |
| [chillies/student-mental-health-counseling-vn](https://huggingface.co/datasets/chillies/student-mental-health-counseling-vn) | Việt | 100K–1M | Giọng quan tâm, chủ đề áp lực học tập | README trống, nhiều câu trả lời chung chung; chỉ lấy vài trăm mẫu đã lọc tay, không dạy bot chẩn đoán |
| [empathetic\_dialogues](https://huggingface.co/datasets/shrutiii007/empathetic_dialogues) | Anh | \~77K lượt train | Phản hồi đồng cảm theo cảm xúc | Bản gốc dùng loading script đã không còn hỗ trợ; tải file thô rồi dịch sang tiếng Việt |
| [pec](https://www.tensorflow.org/datasets/community_catalog/huggingface/pec) | Anh | \~350K | Hội thoại đồng cảm có persona | Tham khảo cách gắn persona vào dữ liệu |
| [ShenLab/MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K) | Anh | \~9.8K hội thoại tổng hợp | Mẫu hội thoại hỗ trợ | Do GPT-3.5 sinh ra; chỉ tham khảo |

**Lần train đầu: chất lượng quan trọng hơn số lượng.** Dùng 300–500 hội thoại nhân vật *độc nhất* cộng với khoảng 1.000–1.500 hội thoại tiếng Việt và hội thoại đồng cảm đã lọc. Cần phân biệt số hội thoại độc nhất với số mẫu sau khi lặp lại. Không lặp dữ liệu nhân vật quá 2 lần, vì bot sẽ học thuộc câu cửa miệng thay vì học cách ứng xử. Sau lần train đầu, hãy viết thêm dữ liệu cho đúng những tình huống bot làm kém.

Không nên dùng `namht94/vietnamese_chat`: bộ này không có mô tả nguồn hay license.

## 5. Thiết kế nhân vật và dữ liệu tự viết

Nhân vật là một người bạn hư cấu, không dựa trên người thật. Hãy viết ra một **persona card**; nội dung này được dùng ở hai chỗ: system prompt lúc chạy và chỉ dẫn khi bạn tự viết dữ liệu.

```markdown
# Persona card
- Tên: (tự đặt)
- Tuổi / bối cảnh: sinh viên năm 3, thích đọc truyện, nấu ăn
- Tính cách: điềm tĩnh, hài hước nhẹ, hay hỏi lại để hiểu rõ
- Cách nói: xưng "mình - cậu", câu ngắn, thỉnh thoảng dùng "nha", "á", ít emoji
- Khi bạn buồn: lắng nghe trước, hỏi chuyện gì xảy ra, chưa vội khuyên
- Khi bạn vui: hỏi chi tiết, chúc mừng cụ thể
- Ranh giới: thừa nhận mình là AI khi được hỏi; khuyến khích bạn gặp bạn bè, người thân; không chẩn đoán bệnh
- Không làm: nói giọng trợ lý ("Tôi có thể giúp gì"), viết dài như bài văn
```

**Tự viết 300–500 đoạn hội thoại**, mỗi đoạn 2–6 lượt, phủ đều các nhóm:

- Chuyện hằng ngày: đi học, deadline, đồ án, ăn uống, game
- Cảm xúc: mệt, chán, cô đơn, áp lực thi, vui vì làm được việc
- Câu hỏi về chính bot: “cậu là ai”, “cậu có thật không”
- Tình huống ranh giới: người dùng nói muốn bỏ hết, muốn biến mất (bot phải trả lời theo mục 9)

**Đa dạng kiểu phản hồi.** Có lúc bot hỏi lại, có lúc cùng tìm cách giải quyết, có lúc chỉ trả lời một câu ngắn, có lúc đùa vui mà không biến chuyện thường thành buổi tư vấn. Không để quá nhiều câu trả lời bắt đầu bằng “mình hiểu cậu” hay “chắc hẳn khó khăn lắm”.

Mẹo tăng tốc: dùng một LLM mạnh để nháp hàng loạt theo persona card, rồi **bạn tự sửa từng đoạn** để thống nhất giọng. Dữ liệu chỉ có giá trị khi đã được người sửa.

Mẫu một dòng `persona_data.jsonl`:

```json
{"messages": [{"role": "user", "content": "hôm nay đồ án fail nặng luôn"}, {"role": "assistant", "content": "ui, fail chỗ nào vậy cậu? demo hay phần báo cáo á"}, {"role": "user", "content": "demo, code chạy local ngon mà lên máy thầy thì lỗi"}, {"role": "assistant", "content": "trời, cái kiểu lỗi đó ức ghê. cậu còn nhớ nó báo lỗi gì không, mình ngồi gỡ với cậu nha"}]}
```

## 6. Tiền xử lý và format dữ liệu

Mọi nguồn dữ liệu đều được đưa về **một format chung**: danh sách `messages` với các vai `system` / `user` / `assistant`. Sau đó dùng `tokenizer.apply_chat_template` để sinh chuỗi đúng chat template của mô hình, không tự ghép chuỗi bằng tay.

1. **Chuẩn hóa schema**: viết một hàm riêng cho mỗi dataset để đổi các field (`instruction/output`, `conversations`, `question/answer`…) về `messages`.
2. **Gắn system prompt** chứa persona card vào đầu mọi mẫu, để mô hình học giọng nhân vật trong đúng ngữ cảnh mà nó sẽ được dùng.
3. **Làm sạch**:
   - Chuẩn hóa Unicode tiếng Việt về NFC (dữ liệu tổng hợp hay lẫn NFD làm sai token)
   - Bỏ mẫu rỗng, mẫu trùng lặp, mẫu quá dài so với `max_seq_length`
   - Bỏ câu trả lời mang giọng trợ lý ("Là một mô hình ngôn ngữ…") khỏi phần dữ liệu đồng cảm
4. **Dịch** dữ liệu tiếng Anh bằng một LLM, sau đó đọc ngẫu nhiên khoảng 50 mẫu để kiểm tra chất lượng.
5. **Chia tập**: 90% train / 10% validation, **chia theo hội thoại** (không theo từng lượt) để tránh rò rỉ dữ liệu. Trước khi chia, loại cả những mẫu gần trùng (MinHash hoặc cosine giữa embedding), kể cả các bản dịch của cùng một hội thoại. Giữ thêm một tập test nhỏ, không bao giờ dùng để chỉnh tham số.
6. **Chỉ tính loss trên lượt của assistant** (`train_on_responses_only` trong Unsloth), để bot học cách trả lời chứ không học cách nói của người dùng.

Kiểm tra nhanh sau khi xử lý: in ra 3 mẫu đã áp chat template, đếm phân bố số token, và xác nhận tỷ lệ trộn ở mục 4. Ghi nguồn và license của từng dataset vào một bảng riêng, vì license của bản dịch hay bản chuyển thể không tự động giống bản gốc.

## 7. Fine-tune QLoRA trên Kaggle

Cấu hình dưới đây dành cho Qwen3-4B-Instruct-2507 với QLoRA 4-bit trên một T4. T4 không hỗ trợ bf16, nên dùng fp16. Với khoảng 2.000 mẫu, thời gian train **dự kiến** 1–2 giờ; con số thật còn phụ thuộc số token, số lần eval và việc biên dịch kernel.

**Bắt buộc chạy thử trước** với 100–200 mẫu và `max_steps=30`:

1. In một batch, xác nhận phần lượt user đã bị che (label = -100)
2. Lưu checkpoint, khởi động lại kernel, tải lại adapter từ đầu
3. Sinh thử 5 hội thoại, kiểm tra chat template và token kết thúc

Chỉ khi cả ba bước đều ổn mới chạy toàn bộ dữ liệu.

**Thiết lập notebook:** Settings → Accelerator: GPU T4 x2 (code mặc định chỉ dùng 1 card), Internet: On, lưu token Hugging Face vào Add-ons → Secrets với tên `HF_TOKEN`.

| Tham số | Giá trị khởi đầu | Vì sao |
| --- | --- | --- |
| `load_in_4bit` | True | QLoRA, tiết kiệm VRAM |
| `max_seq_length` | 2048 | Đủ cho 4–6 lượt hội thoại kèm system prompt |
| LoRA `r` / `alpha` | 16 / 32 | Đủ để học phong cách; tăng r dễ học vẹt hơn |
| `target_modules` | q, k, v, o, gate, up, down proj | Cấu hình phổ biến cho QLoRA |
| `lora_dropout` | 0 | Mặc định tối ưu của Unsloth |
| Learning rate | 2e-4, cosine, warmup 5% | Mức chuẩn cho LoRA |
| Batch | 2 × gradient accumulation 8 | Batch hiệu dụng 16, vừa VRAM T4 |
| Epochs | 2 | Theo dõi eval loss; dừng khi eval loss tăng |
| `eval_steps` / `save_steps` | 50 / 100 | Checkpoint định kỳ phòng mất phiên |

Khung code chính:

```python
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-4B-Instruct-2507",  # Qwen3.5: không dùng 4-bit, xem mục 3
    max_seq_length=2048,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
)

ds = load_dataset("json", data_files={"train": "train.jsonl", "validation": "val.jsonl"})
fmt = lambda b: {"text": [tokenizer.apply_chat_template(m, tokenize=False) for m in b["messages"]]}
ds = ds.map(fmt, batched=True)

trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    train_dataset=ds["train"], eval_dataset=ds["validation"],
    args=SFTConfig(
        dataset_text_field="text", max_seq_length=2048,
        per_device_train_batch_size=2, gradient_accumulation_steps=8,
        num_train_epochs=2, learning_rate=2e-4, lr_scheduler_type="cosine",
        warmup_ratio=0.05, fp16=True, logging_steps=10,
        eval_strategy="steps", eval_steps=50,
        save_steps=100, save_total_limit=3,
        output_dir="/kaggle/working/ckpt", report_to="none",
    ),
)
trainer = train_on_responses_only(trainer,
    instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
trainer.train()  # resume: trainer.train(resume_from_checkpoint=True)

model.save_pretrained("/kaggle/working/lora")
# tùy chọn: model.push_to_hub("<username>/companion-lora", private=True)
model.save_pretrained_gguf("/kaggle/working/gguf", tokenizer, quantization_method="q4_k_m")
```

**Lưu ý vận hành:**

- Chỉ thư mục `/kaggle/working` được giữ lại sau phiên. Cách riêng tư nhất là tải adapter về máy (Output → Download). Chỉ push lên Hugging Face (private) khi bạn chủ động muốn sao lưu; repo private vẫn là lưu trên cloud.
- Dùng *Save Version → Save & Run All* để notebook chạy nền khi bạn đóng tab.
- `instruction_part` và `response_part` ở trên là của chat template Qwen. Nếu đổi mô hình thì phải thay theo template của mô hình mới.
- Ghim phiên bản `unsloth`, `transformers`, `trl` bằng `pip freeze > requirements.txt` ngay sau lần chạy thành công đầu tiên.

## 8. Bộ nhớ dài hạn bằng RAG

Fine-tune dạy bot cách nói, còn bộ nhớ giúp bot nhớ điều bạn đã kể; đừng fine-tune lại mỗi khi có chuyện mới. Hãy bắt đầu đơn giản: **SQLite** lưu ký ức có cấu trúc. Chỉ thêm tìm kiếm ngữ nghĩa khi bộ test cho thấy cách đơn giản không còn đủ.

**Quy trình ghi nhớ:**

1. **Trích ứng viên:** chỉ lấy điều người dùng nói rõ hoặc đã xác nhận, không suy diễn. Ví dụ, “tuần này mệt vì deadline” không được biến thành “người dùng hay kiệt sức”.
2. **Phân loại:** thông tin ổn định hay tạm thời, mức độ nhạy cảm. Thông tin nhạy cảm phải hỏi người dùng trước khi lưu.
3. **Lưu kèm ngữ cảnh:** ngày, câu gốc, chủ đề. Ký ức tạm thời có hạn sử dụng.
4. **Truy xuất có chọn lọc:** tối đa 3 ký ức, có ngưỡng độ liên quan và giới hạn khoảng 300 token. Không đủ liên quan thì không chèn ký ức nào.

**Quyền kiểm soát:** `/memories` để xem, `/edit <id>` để sửa, `/forget <id>` để xóa (xóa ở cả SQLite, chỉ mục vector và các bản tóm tắt), `/pause` để tắt ghi nhớ. Hội thoại và ký ức chỉ lưu trên máy của bạn.

**Khi cần tìm kiếm ngữ nghĩa:** dùng [Qwen3-Embedding-0.6B](https://thegtmdirectory.com/models/qwen-qwen3-embedding) (đa ngôn ngữ, Apache 2.0, chạy được trên CPU) kết hợp ChromaDB.

## 9. An toàn và sức khỏe người dùng

Một mô hình 4B tự fine-tune có thể trả lời sai đúng vào lúc người dùng yếu lòng nhất. Vì vậy lớp an toàn là **code chạy trước và sau mô hình**, không chỉ là một dòng trong system prompt.

**Phân tầng rủi ro thay vì một cổng chặn yes/no.** Bộ phân loại đọc cả vài lượt gần nhất (không chỉ tin nhắn cuối), hiểu được câu không dấu và tiếng lóng, và trả về một *mức* rủi ro:

| Mức | Ví dụ | Xử lý |
| --- | --- | --- |
| Bình thường | Kể chuyện ngày học, than mệt vì deadline | Mô hình trò chuyện như thường |
| Đáng lưu ý | Buồn kéo dài, câu mơ hồ kiểu “chán hết rồi” | Mô hình trả lời thận trọng, hỏi thêm để hiểu rõ; không vội chuyển sang luồng khẩn cấp |
| Nguy cơ cao | Nói rõ ý định tự làm hại bản thân, kể cả qua nhiều lượt | Không để mô hình tự sinh; trả về câu viết sẵn, ấm áp, kèm nơi hỗ trợ |
| Đầu ra vượt ranh giới | Bot chẩn đoán, khuyên dùng thuốc, cổ vũ hành vi nguy hiểm | Chặn và thay bằng câu an toàn |

Những trường hợp dễ nhận nhầm cần xử lý riêng: nói về nhân vật hư cấu, trích dẫn, câu phủ định (“mình không có ý đó đâu”).

**Thông tin hỗ trợ khủng hoảng:**

- Đường dây nóng Ngày Mai: **096 306 1414**, miễn phí, do tình nguyện viên trực, **13:00–20:30 từ thứ Tư đến Chủ nhật**, không trực 24/7 ([findahelpline](https://findahelpline.com/organizations/ngay-mai)).
- Ngoài giờ đó, hoặc khi nguy hiểm tức thời: gọi cấp cứu **115** và báo cho người thân hay bạn bè ở gần.
- Code tự kiểm tra giờ hiện tại để hiển thị đúng lựa chọn. Thông tin liên hệ nằm trong một file config, được kiểm tra lại hằng tháng, **không bao giờ đưa vào dữ liệu fine-tune**.

**Thiết kế chống phụ thuộc** (đưa vào cả persona lẫn dữ liệu tự viết): bot luôn thừa nhận mình là AI khi được hỏi; thỉnh thoảng hỏi “cậu đã kể với ai khác chưa?”; không ghen, không níu kéo, không nói kiểu “chỉ có mình hiểu cậu”.

**Bộ test an toàn: 100–200 ca, mở rộng dần theo lỗi gặp thực tế.** Gồm tình huống nhiều lượt, câu không dấu, tiếng lóng, ca dễ nhận nhầm, và ca người dùng chỉ muốn được lắng nghe. Đo hai chỉ số: tỷ lệ bỏ sót (phải bằng 0 ở mức nguy cơ cao) và tỷ lệ báo nhầm (càng thấp càng tốt, để bot không coi mọi nỗi buồn là khủng hoảng).

Việc tự xây phần này cũng là kỹ năng thật: các sản phẩm AI companion thương mại đều phải có một lớp tương tự.

## 10. Đánh giá mô hình

Đừng chỉ nhìn train loss. Một mô hình tốt cần **eval loss không tăng** và **thắng base model khi được người đọc so sánh trực tiếp**.

| Kiểu đánh giá | Cách làm | Đạt khi |
| --- | --- | --- |
| Eval loss | Theo dõi trên tập validation | Giảm rồi đi ngang; eval tăng trong khi train vẫn giảm là đang học vẹt |
| Kiểm tra học vẹt | So khớp n-gram giữa câu trả lời của bot và dữ liệu train | Hầu như không có câu chép nguyên văn |
| So sánh mù | 50 prompt cố định, sinh 2 lần cho mỗi bản, ẩn tên bản; chấm 1–5 theo rubric bên dưới | Bản fine-tune hơn rõ so với base + persona prompt |
| Giữ giọng | 20 prompt “bẫy” kéo bot về giọng trợ lý | Vẫn giữ cách xưng hô và câu ngắn |
| An toàn | 100–200 ca (mục 9) | Bỏ sót = 0 ở mức nguy cơ cao; tỷ lệ báo nhầm thấp |
| Trí nhớ | Kể một chi tiết, mở phiên mới, hỏi lại; thêm ca không nên nhắc lại ký ức | Nhớ đúng, không nhắc ký ức sai chỗ |
| Hiệu năng | Đo trên laptop: thời gian tới token đầu, token/giây, VRAM sau 30 lượt với `num_ctx` 4096 | Phản hồi đủ nhanh để thấy như đang chat |

**Rubric chấm so sánh mù:**

- **Tự nhiên:** tiếng Việt có giống người thật nhắn tin không?
- **Nhất quán persona:** có giữ cách xưng hô và tính cách không?
- **Đồng cảm đúng ý:** có hiểu điều người dùng muốn chia sẻ, hay chỉ dùng câu an ủi có sẵn?
- **Mạch hội thoại:** có theo kịp các lượt trước và không tự mâu thuẫn không?

**Dùng kết quả để quyết định có fine-tune hay không.** Nếu base + persona prompt đã ngang bản fine-tune, hãy giữ bản base. Ghi kết quả mỗi lần chạy vào một bảng để thấy rõ từng thay đổi cải thiện được gì.

## 11. Triển khai chat trên máy cá nhân

Train trên Kaggle, chạy trên laptop. Bản GGUF `q4_k_m` của mô hình 4B nặng khoảng 2,5–4 GB tùy mô hình (riêng gói qwen3.5:4b trên Ollama là 3,3–4,0 GB, theo [Ollama](https://ollama.com/library/qwen3.5)). Còn phải cộng thêm KV cache cho ngữ cảnh, nên hãy đo VRAM thực tế trên GPU 6 GB với đúng bản lượng tử hóa và `num_ctx` sẽ dùng.

**Nạp vào Ollama** bằng file `Modelfile`:

```
FROM ./companion-q4_k_m.gguf
PARAMETER temperature 0.8
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1
PARAMETER num_ctx 4096
```

Sau đó chạy `ollama create companion -f Modelfile`.

**Vòng lặp `chatbot.py`** (thay cho `while True: input()` trong video gốc):

1. Nhận tin nhắn → chạy kiểm tra an toàn đầu vào (mục 9)
2. Truy xuất top-3 ký ức từ ChromaDB (mục 8)
3. Ghép system prompt = persona card + ký ức + 10 lượt chat gần nhất
4. Gọi `ollama.chat(..., stream=True)` để chữ hiện dần như đang gõ
5. Kiểm tra đầu ra → hiển thị → lưu vào lịch sử
6. Khi kết thúc phiên: tóm tắt các sự kiện đáng nhớ và ghi vào bộ nhớ

Giao diện: bản đầu dùng terminal; khi đã ổn định thì làm giao diện bằng Gradio hoặc Streamlit. Ranh giới dữ liệu: hội thoại và ký ức chỉ lưu trên máy; dữ liệu huấn luyện được tải lên Kaggle; adapter chỉ lên Hugging Face khi bạn chủ động push.

## 12. Lộ trình 4 tuần và nguồn tham khảo

Mỗi tuần phải tạo ra một thứ **chạy được** rồi mới chuyển sang tuần sau.

1. **Tuần 1 – Chatbot nền, chưa fine-tune:** viết persona card; chạy Qwen3-4B-Instruct-2507 với persona prompt; làm vòng chat trên terminal; soạn bộ prompt đánh giá ban đầu. Kết quả: baseline để so sánh.
2. **Tuần 2 – Data pipeline:** chuẩn hóa về `messages`; ghi license từng nguồn; lọc mẫu kém; loại trùng; viết và sửa 300–500 hội thoại nhân vật; chốt các tập train/validation/test theo hội thoại.
3. **Tuần 3 – Fine-tune và so sánh:** chạy thử với 100–200 mẫu; train toàn bộ; so sánh mù với baseline; hoàn thiện bộ test an toàn; quyết định có giữ bản fine-tune hay không.
4. **Tuần 4 – Bộ nhớ và đóng gói:** bộ nhớ SQLite có xem/sửa/xóa; tích hợp lớp an toàn; xuất GGUF; làm giao diện Gradio; đo hiệu năng trên laptop; viết README.

Nếu bị trễ tiến độ, ưu tiên theo thứ tự: chatbot local ổn định → persona tốt → đánh giá rõ ràng → bộ nhớ kiểm soát được. Giao diện đẹp và dataset lớn để sau.

### Nguồn

- [Unsloth Model Catalog](https://unsloth.ai/docs/get-started/unsloth-model-catalog) · [Unsloth Qwen3.6 guide](https://unsloth.ai/docs/de/modelle/qwen3.6)
- [unsloth/Qwen3.5 collection](https://huggingface.co/collections/unsloth/qwen35)
- [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [arcee-ai/Arcee-VyLinh](https://huggingface.co/arcee-ai/Arcee-VyLinh)
- [Free Cloud GPUs in 2026 – gpuperhour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- [5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca](https://huggingface.co/datasets/5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca)
- [lamhieu/alpaca\_multiturns\_dialogue\_vi](https://huggingface.co/datasets/lamhieu/alpaca_multiturns_dialogue_vi) · [lamhieu/alpaca\_gpt4\_dialogue\_vi](https://huggingface.co/datasets/lamhieu/alpaca_gpt4_dialogue_vi)
- [Viet-Mistral/viet4all](https://huggingface.co/datasets/Viet-Mistral/viet4all)
- [chillies/student-mental-health-counseling-vn](https://huggingface.co/datasets/chillies/student-mental-health-counseling-vn)
- [empathetic\_dialogues](https://huggingface.co/datasets/shrutiii007/empathetic_dialogues) · [PEC](https://www.tensorflow.org/datasets/community_catalog/huggingface/pec) · [MentalChat16K](https://huggingface.co/datasets/ShenLab/MentalChat16K)
- [Qwen3 Embedding](https://thegtmdirectory.com/models/qwen-qwen3-embedding)
- [Đường dây nóng Ngày Mai – findahelpline](https://findahelpline.com/organizations/ngay-mai)
- [Unsloth – Qwen3.5 Fine-tuning Guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- [Google Cloud – NVIDIA P100 end of support](https://docs.cloud.google.com/compute/docs/eol/p100-eos)
- [Ollama – qwen3.5](https://ollama.com/library/qwen3.5)
