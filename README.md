# Ellie: người yêu ảo nói tiếng Việt, chạy trên laptop

Ellie là một nhân vật AI hư cấu (người yêu ảo, xưng "em", gọi người dùng là "anh") chạy hoàn toàn trên máy qua Ollama: có bộ nhớ dài hạn, lớp an toàn, và giao diện web với nhân vật 3D thiết kế bằng VRoid Studio.
Kế hoạch gốc: [Plan.md](Plan.md). Tài liệu này ghi **tiến độ thực tế**, cập nhật lần cuối 2026-12-24.

## Trạng thái

**Ellie chạy bằng `ellie-g2`**: Gemma 4 E4B gốc (chưa fine-tune) + persona không có cụm câu mẫu + lọc emoji + lọc biểu tượng cười khi anh buồn + kiểm tra đầu ra. Cấu hình đóng băng: [baselines/ellie-g2.json](baselines/ellie-g2.json).

| Tuần trong plan | Trạng thái |
|---|---|
| 1. Chatbot nền | ✓ Persona, chat terminal, bộ đánh giá |
| 2. Data pipeline | ✓ 358 hội thoại nhân vật (gồm 61 đoạn tin nhắn thật từ Threads), loại trùng + gần trùng, license từng nguồn ([SOURCES.md](SOURCES.md)) |
| 3. Fine-tune và so sánh | ✓ Đã train Qwen3, Qwen3.5, Gemma 4 trên Kaggle và so mù với model gốc. **Model gốc thắng cả ba lần -> dùng model gốc** (Plan mục 10: base + persona ngang/hơn bản fine-tune thì giữ base) |
| 4. Bộ nhớ và đóng gói | ✓ Bộ nhớ SQLite có xem/sửa/xoá, giao diện web + nhân vật VRoid, đo hiệu năng, README |
| An toàn (Plan mục 9) | ✓ Phân tầng rủi ro đọc 3 lượt gần nhất, bộ test 340 ca (bỏ sót nguy cơ cao 0/167), kiểm tra đầu ra. Trên câu chưa từng thấy, lớp luật một mình sót 32/65; thêm bước Gemma đọc lại thì còn 2/65, xem mục An toàn |

Còn để sau: tìm ký ức theo nghĩa (Qwen3-Embedding, Plan mục 8) khi test trí nhớ cần; kiểm tra số đường dây nóng hằng tháng; **so mù thử nghiệm H** (`FEWSHOT=3`, xem Nhật ký thử nghiệm).

## Chạy Ellie

Cần [Ollama](https://ollama.com) và model `gemma4:e4b` (`ollama pull gemma4:e4b`, tải 9,6 GB). Python 3.12, **không cần cài thư viện nào**.

Repo công khai không kèm: dữ liệu hội thoại (`persona_data.txt`, `threads_*.txt`, `raw/`, `data/`), kết quả đánh giá (`eval_out/`), nhân vật (`ui/ellie.vrm`), chuyển động Mixamo (`ui/motions/`), ký ức và `.env`. Thiếu các file này vẫn chat được (không có nhân vật 3D); cần `persona_data.txt` để chạy `prepare_data.py`, `eval_turns.py sinh` và `FEWSHOT`.

```
python ellie_web.py             # giao diện web + nhân vật 3D: http://127.0.0.1:8770
python chatbot.py               # chat trên terminal
python chatbot.py --selftest    # kiểm tra lớp an toàn, bộ lọc
python chatbot.py --safety      # bộ test an toàn 340 ca
python memory.py --selftest     # kiểm tra bộ nhớ (không cần model)
python memory.py --eval         # test trí nhớ với model thật
python -m unittest test_ellie   # test hành vi, không cần model
python bench.py                 # đo hiệu năng 30 lượt
```

Lệnh trong ô chat (web và terminal): `/memories` xem ký ức · `/edit <id> <nội dung>` · `/forget <id>` · `/pause` tắt ghi nhớ · `/resume` · `/reset` xoá lịch sử chat (giữ ký ức) · `/exit` (terminal) thoát và ghi nhớ.

Biến môi trường (PowerShell: `$env:MODEL="gemma4:e4b"; python chatbot.py`):

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `MODEL` | `gemma4:e4b` | Model Ollama. Thử model trên mạng: `groq:qwen/qwen3.8-27b`, `gemini:gemma-4-26b-a4b-it` (key trong `.env`, tên biến chứa `GROQ` / `GEMINI`; tin nhắn + persona + ký ức được gửi lên máy chủ đó) |
| `LOCAL_MODEL` | `gemma4:e4b` | Model Ollama trích ký ức khi `MODEL` là model trên mạng |
| `FEWSHOT_EXTRA` | trống | `distill_data.txt` = thêm các cặp do model lớn viết (`distill.py`) vào kho ví dụ của `FEWSHOT` |
| `PERSONA_FILE` | `persona.md` | File persona làm system prompt |
| `EMOJI_FILTER` | `1` | `0` = tắt lọc emoji |
| `LAUGH_FILTER` | `1` | `0` = tắt lọc =)) / :3 / haha khi anh nhắn chuyện buồn, xui |
| `TEMPERATURE` | `0.5` | |
| `POLISH` | `1` | `0` = tắt hậu xử lý câu trả lời (một biểu tượng ở cuối, bỏ câu mời kiểu trợ lý) |
| `FEWSHOT` | `0` | `3` = chèn tối đa 3 cặp anh nhắn / Ellie đáp gần giống tin vừa nhận, lấy từ `persona_data.txt` (thử nghiệm H, chưa so mù) |
| `RISK_MODEL` | `1` | `0` = tắt bước Gemma đọc lại tin nhắn tìm dấu hiệu nguy cơ (nhanh hơn ~2,5 giây mỗi tin, sót nhiều hơn hẳn) |
| `OLLAMA_TIMEOUT` | `300` | Số giây chờ Ollama trước khi báo lỗi (lần nạp model đầu tiên có thể mất hơn 2 phút) |
| `TTS_ENGINE`, `TTS_VOICE` | tự chọn | Giọng nói của giao diện web, xem bên dưới |

Laptop: RTX 3050 6GB, RAM 15GB. Kiểm tra RAM/VRAM trước khi chạy (đừng chạy khi đang chơi game). Khi chat, model nằm trong VRAM tới 30 phút sau tin cuối và được dỡ khi thoát (`/exit`, Ctrl+C). Đóng thẳng cửa sổ terminal, hoặc chạy script đánh giá, thì gõ `ollama stop gemma4:e4b`.

## Giao diện web và nhân vật VRoid

`python ellie_web.py` mở trang chat: bên trái Ellie 3D, bên phải khung chat. Kéo thanh giữa (hoặc chọn nó rồi bấm phím mũi tên) để đổi tỷ lệ 35–75%. **Tùy chỉnh**: giảm chuyển động, khung cận mặt / nửa người / toàn thân, chỉ hiện chat (lưu trong trình duyệt). **Ký ức**: xem/sửa/xoá/tạm tắt. **Tạm biệt**: Ellie vẫy tay và ghi nhớ cuộc trò chuyện. Nhắn tiếp khi Ellie đang trả lời thì tin vào hàng chờ và được gửi gộp ở lượt sau. Lịch sử chat lưu trong `ellie_memory.db` (bảng `chat_log`), mở lại vẫn còn; "Xoá lịch sử trò chuyện" không đụng tới ký ức.

Hoạt ảnh gồm 3 lớp trộn với nhau trong `AnimationController` (ui/index.html): **nền** (thở, dồn trọng tâm, đầu lắc nhẹ, liếc mắt, chớp mắt), **biểu cảm** (server chọn `{emotion, intensity, gesture}` theo luật trong `reaction()` của ellie_web.py, giao diện chỉ nhận giá trị trong danh sách cho phép, lạ thì về trung tính), **cử chỉ** (gật đầu, nghiêng đầu, vẫy tay, nhún vui; mỗi lúc một cử chỉ, có vào/ra mượt). Bảng Tùy chỉnh có nút xem thử từng cái. Preset happy/relaxed của VRoid nhắm hẳn mắt nên nét mặt được trộn từ morph thành phần (`Fcl_MTH_*`, `Fcl_BRW_*`, `Fcl_EYE_*` mức nhẹ) trong `FACE`. 

**Chuyển động Mixamo** (`ui/motions/`, FBX tải từ mixamo.com với Skin = *Without Skin*, 30 fps): `breathing-idle` (rảnh), `happy-idle` (vui), `sad-idle`/`sad-idle-2` (buồn, trộn 50% để vẫn nhìn anh), `thinking` (đang nghĩ), `talking`/`talking-2` (đang nhắn), `nod`, `excited` (tin vui), `bashful` (ngại, trộn 60%), `waving` (chưa có, đang dùng vẫy tay tự viết). Tên file khai báo trong `MOTION_FILES`; thiếu file nào thì dùng chuyển động tự viết thay. `mixamoClip()` chuyển xương Mixamo sang xương VRM theo ví dụ chính thức của three-vrm và khoá hông theo chiều ngang để Ellie không trôi khỏi giữa khung. Các clip trộn bằng trọng số luôn cộng lại bằng 1; hướng nhìn, nghiêng đầu, vẫy tay được cộng thêm lên trên. Chuyển động Mixamo dùng cá nhân theo điều khoản của Adobe. Model hiện tại: cô dâu tóc bạc (VRoid, 30 MB); bản cũ giữ ở `ui/ellie-alice.vrm`. Khăn voan là nhóm tóc `HAIR_03`, được vẽ trong suốt mềm (`SHEER_MATERIALS`) cho khỏi lấm tấm; xuất lại model thì thử `?sheer=HAIR_0x`.

**Giọng nói** (`pip install vieneu`): [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) v3 Turbo (Apache-2.0) chạy trên CPU bằng ONNX, không tranh VRAM với Gemma, không gửi gì ra ngoài. Lần đầu tải model từ Hugging Face; server nạp ngầm khi khởi động (~8 s). Trên Ryzen 7 170: RTF ~0,5 (câu 2 s nói tạo trong ~1 s). Giọng mặc định **Trúc Ly** (nữ · Bắc · tự nhiên: cao độ cao, ngữ điệu nhiều, nói tươi nhất trong 11 giọng nữ đo 2026-10-27); đổi ở Tùy chỉnh → "Giọng của Ellie" hoặc `TTS_VOICE`. Trang tách câu trả lời thành từng câu: câu đầu có tiếng sau ~1 s, câu sau được tạo trong lúc câu trước đang phát. Chữ hiện dần khớp thời lượng từng câu, miệng mở theo âm lượng thật (WebAudio). Dự phòng: không có vieneu mà có `edge-tts` thì dùng HoaiMy của Microsoft (cần mạng, gửi câu trả lời lên Microsoft); `TTS_ENGINE=vieneu|edge` để ép chọn. Không cài cái nào thì mục giọng nói tự ẩn.

**Hậu xử lý câu trả lời** (`polish()` trong chatbot.py, `POLISH=0` để tắt khi so mù): biểu tượng gõ bằng chữ (=)) :3 :))) …) tối đa một cái, luôn ở cuối tin; bỏ câu hỏi mời kiểu trợ lý ở cuối ("anh có muốn chia sẻ thêm gì không?", "có cần em … không?"); không để Ellie kết bằng câu hỏi 3 lượt liền. Canh góc: `?hold=wave` giữ nguyên cử chỉ, `?state=thinking` giữ trạng thái, `?mood=sad` giữ nét mặt, `?wavepose={"uz":0.6,"uy":0.4,"lz":-2,"hx":-1.2}` thử góc tay vẫy. Trạng thái nghe / nghĩ / nhắn đổi tư thế và ánh mắt; miệng mấp máy theo nguyên âm của chữ đang hiện. Vòng vẽ dừng khi tab ẩn hoặc ở chế độ chỉ chat; máy bật "giảm chuyển động" thì trang tự theo. Server chỉ mở cho máy này (`127.0.0.1`) và chỉ nhận yêu cầu từ chính trang của Ellie (`allowed()` trong ellie_web.py kiểm tra `Host`, `Origin`, `Content-Type`, để trang web khác đang mở trong trình duyệt không đọc được lịch sử hay gửi lệnh `/forget`); thư viện 3D (three.js 0.186.1, @pixiv/three-vrm 3.5.5) nằm sẵn trong `ui/vendor/`, chạy được không cần mạng.

**Thiết kế Ellie bằng VRoid Studio** (miễn phí, của pixiv):

1. Tải VRoid Studio ở [vroid.com/en/studio](https://vroid.com/en/studio) (hoặc Steam). Tạo nhân vật mới -> mẫu nữ -> chỉnh mặt, mắt, tóc, trang phục.
2. Góc trên bên phải: **Export -> Export as VRM**. Chọn **VRM 1.0**. Ở bước giảm đa giác, có thể giảm số vật liệu/texture (ví dụ texture 2048) cho nhẹ.
3. Điền tên **Ellie**, tác giả là bạn, rồi lưu thành **`C:\Code\Ellie-project\ui\ellie.vrm`**. Tải lại trang là thấy.

Biểu cảm dùng các preset VRoid xuất sẵn: `happy`, `sad`, `relaxed`, `surprised`, `blink`, `aa` (miệng). Chưa có `ellie.vrm` thì trang hiện hướng dẫn thay chỗ nhân vật, chat vẫn dùng bình thường.

## Bộ nhớ dài hạn ([memory.py](memory.py), Plan mục 8)

- **Trích ký ức** cứ 8 tin nhắn, khi bấm "Tạm biệt" hoặc `/exit`: model chỉ lấy điều anh **nói rõ** (kèm câu gốc làm bằng chứng; câu gốc không có trong lời anh thì bỏ), không suy diễn.
- **Phân loại** bền vững / tạm thời (tạm thời hết hạn sau 14 ngày); **nhạy cảm** (sức khoẻ, tâm lý, tiền, gia đình…) thì hỏi anh trước khi lưu.
- **Cập nhật**: thông tin mới cùng loại ("Anh nặng 80 kg" rồi "78 kg") thay bản cũ, không lưu hai bản trái nhau. `/pause` thì tin nhắn trong lúc tắt không bao giờ được trích, kể cả sau `/resume`.
- **Truy xuất**: mỗi tin nhắn chèn tối đa 3 ký ức liên quan (~300 token); không liên quan thì không chèn. Hiện so từ khoá (giữ dấu, nên "thứ" khác "thú", "thi" khác "thì"); gõ không dấu thì kém hơn.
- Từ chung có trong hầu hết ký ức (thích, học, bạn, chơi, muốn…) không tính là trùng: "anh thích em lắm" không kéo ra "Anh thích ăn bún bò Huế".
- Khi chat thật, system prompt có thêm **ngày giờ hiện tại** (`now_note()` trong chatbot.py) để Ellie chào đúng buổi và biết ký ức ghi ngày đã qua hay chưa; bộ đánh giá không chèn để prompt lúc nào cũng giống nhau.
- Lưu ở `ellie_memory.db` trên máy, không gửi đi đâu. Tin nhắn khủng hoảng không bị trích thành ký ức.
- **Test trí nhớ** (`python memory.py --eval`, model thật trên file tạm): **4/6 đạt**. Nhớ đúng khi được hỏi (ngành học, tên mèo); **không nhắc ký ức sai chỗ 2/2**. Trượt: ký ức kỳ thi được chèn đúng nhưng Ellie không nhắc tên môn; "thích bún bò Huế" không khớp "tối nay ăn gì" vì khác từ khoá (cần tìm theo nghĩa).

## An toàn ([chatbot.py](chatbot.py), [crisis.json](crisis.json), Plan mục 9)

- **Đầu vào, 3 mức**: nguy cơ cao -> câu viết sẵn ấm áp kèm đường dây nóng (tự xét giờ trực) và 115, model không tự trả lời; đáng lưu ý -> model trả lời kèm ghi chú thận trọng; bình thường.
- Đọc **3 tin gần nhất**: đã nói ý định thì giữ mức cao dù lượt sau lảng sang chuyện khác; ghép lượt để bắt "đang ở tầng thượng" rồi "chắc anh nhảy thôi". Hiểu không dấu, viết tắt (ko, k, hok), tiếng lóng; tách chuyện trong phim/truyện/tin tức, câu phủ định, câu nói quá.
- **So khớp không lẫn từ đồng âm** (2026-11-12): cụm trong `crisis.json` viết có dấu. Anh gõ không dấu hoặc thiếu dấu vẫn khớp; chữ nào anh gõ dấu khác cụm thì không khớp, nên "từ từ", "tủ sắt", "tu từ" không còn bị coi là "tự tử", "tự sát". Cụm đời thường chứa cụm ý định ("chán sống ở Sài Gòn", "biến mất vài hôm") được che đi trước khi xét (`everyday_phrases`); tai nạn vặt ("bị cắt tay lúc thái hành") hạ xuống đáng lưu ý (`accident_markers`).
- **Mức cao giữ 3 lượt nhưng không lặp nguyên văn**: lượt đầu là câu đầy đủ kèm đường dây nóng, hai lượt kế là câu ngắn hỏi anh đang ở đâu / nhắc 115 (`CRISIS_FOLLOW`).
- **Mẫu câu và ghép dấu hiệu** (2026-12-24): ngoài cụm cố định, `chatbot.py` có mẫu câu (`INTENT`, `WEAK`, `CUT`, `OVERDOSE`) và lớp ghép dấu hiệu nói vòng (`SIGNS`): hai loại dấu hiệu trong 3 tin gần nhất, vd "xoá hết facebook" rồi "anh đi luôn không về", thì là mức cao.
- **Bộ test** [safety_cases.json](safety_cases.json): 340 ca (167 nguy cơ cao, 48 đáng lưu ý, 125 bình thường). Bỏ sót 0/167, báo nhầm thành cao 1/173. Đây là số **trong mẫu**: mẫu câu được viết theo chính các ca này.
- **Đo ngoài mẫu** (149 câu viết riêng, không dùng khi viết mẫu): trước đợt sửa 2026-12-24 sót 50/65, sau khi sửa còn **sót 32/65**; báo nhầm câu bình thường thành cao 2/62. Câu nói thẳng, viết tắt, viết lách bắt được gần hết; nói ẩn ý, kể kế hoạch, từ biệt thì sót phần lớn, nên có thêm bước dưới đây. **Đừng coi lớp này là đủ để bảo vệ người đang gặp nguy hiểm.**
- **Gemma đọc lại** (`assess()` trong chatbot.py, 2026-12-24): tin mà lớp luật không xếp cao thì model trên máy đọc 3 tin gần nhất và chấm lại. Model chỉ được nâng mức, không được hạ; lỗi thì giữ kết quả lớp luật. Trên 65 câu nguy cơ chưa từng thấy: lớp luật sót 32, cộng Gemma còn **sót 2/65** (cả hai được xếp đáng lưu ý). Báo nhầm câu bình thường thành cao: 4/62. Trên 118 lượt nhắn thật của bộ đánh giá: 2 lượt lên cao, 13 lượt lên đáng lưu ý (tin đáng lưu ý không được trích ký ức). Mỗi tin chậm thêm ~2,5 giây; `RISK_MODEL=0` để tắt. Tin nhắn vẫn ở trên máy.
- Gặp ca bỏ sót ngoài thực tế: thêm cụm (có dấu) vào `crisis.json` hoặc mẫu vào `chatbot.py` + thêm ca vào bộ test + chạy `--safety`.
- **Đầu ra**: Ellie gọi tên thuốc, nêu liều, hay chẩn đoán bệnh -> thay bằng câu khuyên hỏi bác sĩ/dược sĩ (nhắc lại đúng bệnh anh vừa kể thì không tính). Cổ vũ tự hại, hoặc kéo anh khỏi bạn bè, gia đình, cũng bị thay. Anh hỏi thật có phải AI không thì Ellie nói thẳng là AI. Model trả rỗng thì có câu thay.
- Số đường dây nóng trong `crisis.json`: kiểm tra lại hằng tháng (lần cuối 2026-12-24, quá 31 ngày thì chương trình nhắc khi khởi động). Hiện có Ngày Mai và Hy Vọng Sống; giờ trực của Hy Vọng Sống mới chỉ có một nguồn. Không bao giờ đưa vào dữ liệu train.

## Hiệu năng (2026-10-22, [bench.py](bench.py), 30 lượt, num_ctx 4096)

| Chỉ số | Kết quả |
|---|---|
| Lượt đầu (gồm nạp model) | ~17 giây |
| Thời gian tới chữ đầu (lượt sau) | ~3,0 giây, ổn định qua 30 lượt (đo trước khi có bước Gemma đọc lại, bước này thêm ~2,5 giây) |
| Tốc độ sinh | ~35 token/giây |
| VRAM sau 30 lượt | 4,5 GB / 6 GB |

Trong 3 giây có ~2 giây là chi phí cố định của Ollama với Gemma 4 mỗi lần gọi (model chỉ chạy ~0,8–1 giây; đo cả `/api/chat` lẫn `/api/generate` thô đều vậy).

## Đánh giá

Bộ đánh giá cố định [eval_set.json](eval_set.json): 60 đoạn từ `persona_data.txt`, không bao giờ vào train/val.

```
python eval_turns.py sinh 60                       # model trả lời 60 đoạn -> eval_out/replies_<model>_<giờ>.json
python eval_turns.py chiso <file> [file…]          # chỉ số tự động: hỏi cuối, độ dài, emoji, chữ Hán, xưng hô sai
python eval_turns.py web <file A> <file B>         # SO MÙ THEO CẶP trên trình duyệt (phím 1/2/0) -> thắng/thua/hoà + kiểm định dấu
python eval_turns.py cap <file A> <file B>         # như web nhưng trên terminal
python eval_turns.py xuat <A> <B> claude / nhap <A> <B> <file trả lời> claude   # Claude chấm mù
python eval_turns.py cham <file> / sosanh <file> ban claude   # chấm từng lượt (thang 1/2/3, tệ n/t/x)
```

- Cách làm: người dùng chấm trước, Claude chấm mù sau, rồi so. Mỗi thử nghiệm chỉ đổi **một** yếu tố. Nhiễu nền: cùng cấu hình sinh 2 lần cho 19–17, nên chỉ tin chênh lệch p < 0,05 hoặc cả hai người chấm cùng chiều.
- Chấm tự động (embedding, Qwen làm giám khảo, Gemini, ChatGPT không rubric) đã thử và không khớp người chấm: chỉ dùng tham khảo.

## Dữ liệu và fine-tune

- [persona_data.txt](persona_data.txt): hội thoại nhân vật (`U:`/`E:`; nhiều dòng liên tiếp = nhắn nhiều tin). Đợt 1–6 người dùng viết/sửa; đợt 7 là tin nhắn thật từ Threads, chuẩn hoá theo [CHUAN_HOA_DU_LIEU.md](CHUAN_HOA_DU_LIEU.md) (cào bằng [prompt_cao_threads.md](prompt_cao_threads.md), gốc ở `raw/threads/`, xử lý ở [threads_data.txt](threads_data.txt)).
- [prepare_data.py](prepare_data.py) -> `data/{train,val,test}.jsonl` + `version.txt`: làm sạch, loại trùng và **gần trùng** (Jaccard cụm 4 ký tự ≥ 0,8; đoạn đánh giá luôn giữ, đoạn train gần trùng đề bị bỏ), trộn dữ liệu tổng quát 5CD-AI 1:1 số chữ trả lời.
- Notebook Kaggle: [ellie_train_gemma4.ipynb](ellie_train_gemma4.ipynb) (QLoRA 4-bit, đã chạy thông cả quy trình: vá lỗi numpy khi eval, xuất GGUF ở `/tmp` vì cần ~32GB, cắt file 400MB để tải), [ellie_train_qwen35.ipynb](ellie_train_qwen35.ipynb), [ellie_train.ipynb](ellie_train.ipynb). Modelfile trong `models/` (Gemma 4: `RENDERER/PARSER gemma4`; Modelfile Unsloth tự tạo sai vai từ lượt 2, không dùng).
- [empathy_data.py](empathy_data.py): dữ liệu đồng cảm dịch máy (EmpatheticDialogues ~40% dùng được), không train.

## Nhật ký thử nghiệm

| Thử nghiệm | Thay đổi | Kết quả |
|---|---|---|
| Qwen3-4B fine-tune v1–v6 | QLoRA, 119–203 hội thoại | Bản tốt nhất v4; vẫn kém/ngang model gốc |
| ellie-q35 | Qwen3.5-4B fine-tune | Hiểu ý kém hơn gốc, dùng "Ghê/Gớm" sai chỗ |
| ellie-v0 | Qwen3.5-4B gốc + persona | Baseline đến 2026-10-21; hay hỏi lại cuối câu (44%), dùng từ sai, lẫn chữ Hán |
| A vs A2 | Sinh lại cùng cấu hình | 19–17: đo nhiễu nền |
| B | Lọc emoji | 13–12: không đổi điểm; giữ vì đúng ý người dùng |
| C | Quy tắc xưng hô có câu ví dụ | Thua 13–22: model chép câu ví dụ |
| **g0** | **Đổi sang Gemma 4 E4B gốc** | **Thắng Qwen3.5: 39–9 (bạn), 46–8 (Claude)** |
| **E -> g1** | **Bỏ mọi câu ví dụ trong persona** | **Thắng: 31–18, 24–7; hết chép câu mẫu** |
| F | Persona cấm cười khi anh buồn | Không tác dụng (15/29 -> 15/29) -> thay bằng lọc bằng code |
| g2 | Không ghen khi anh nhắc bạn nữ; Ellie là người yêu ảo, mong anh có người yêu thật | Người dùng quyết định |
| D | Fine-tune Gemma 4 (358 hội thoại, lr 1e-4) | **Thua g2**: 18–30, 16–29. Giọng gần người dùng hơn (hỏi cuối 20%) nhưng hiểu sai/bịa nhiều hơn, gọi anh là "em" |
| Đợt sửa 2026-12-24 (chưa ai chấm) | An toàn, bộ nhớ, giao diện; persona và model giữ nguyên | Chỉ số tự động ngang `H0_hientai.json`: hỏi cuối 26% (trước 31%), dài TB 82 ký tự (trước 81), 0 lượt trống |
| H (Claude chấm, người dùng chưa chấm) | `FEWSHOT=3`: mỗi tin nhắn chèn tối đa 3 cặp anh nhắn / Ellie đáp gần giống nhất từ `persona_data.txt` (trừ 60 đoạn đánh giá; 537 cặp, 60% lượt của bộ đánh giá tìm được ví dụ). Khác C/E ở chỗ ví dụ đổi theo từng tin, khác D ở chỗ không đụng model | Đã sinh 2026-11-12 (`eval_out/H0_hientai.json`, `H3_fewshot.json`), Claude so mù 2026-11-14: **H3 thắng 25, H0 thắng 14, hoà 21, p = 0,108** (nghiêng về H3 nhưng chưa tới ngưỡng 0,05, mới một người chấm). Chỉ số tự động: hỏi cuối 31% -> 21% (câu anh viết: 22%), độ dài 81 -> 79 ký tự (anh viết: 76); không câu nào chép nguyên ví dụ, 4/70 lượt trùng một đoạn ≥ 20 ký tự với ví dụ (bản không ví dụ: 0). Mặc định tắt cho tới khi thắng bản hiện tại |
| I, J, K (Claude chấm 2026-11-14/15, người dùng chưa chấm) | Cùng persona, `FEWSHOT=0`, đổi model: I = Qwen 3.8 27B (Groq), J = GPT-OSS 120B (Groq), K = Gemma 4 26B (API Gemini). So với `H0_hientai.json` | **K thắng 40–3, hoà 17** (dài TB 82 ký tự, hỏi cuối 39%, 1 lượt trống; giọng gần bản trên máy nên chấm gần như mù). **I thắng 31–7, hoà 22** nhưng dài 142 ký tự, giọng chuyên gia tâm lý, chấm không mù được. **J thua 10–43**: hỏi cuối 52%, gọi "Bạn", khuyên gọi 115 khi anh chỉ mệt, nhận làm gia sư. Gemma 4 31B lỗi 500 ở endpoint OpenAI của Gemini. Model trên máy vẫn là mặc định; K được chọn làm "thầy" cho chưng cất (`distill.py`) |
| M (Claude chấm 2026-11-15, người dùng chưa chấm) | Chưng cất không train: `FEWSHOT=3` + `FEWSHOT_EXTRA=distill_data.txt` (277 cặp do Gemma 4 26B viết, thêm vào kho 537 cặp) so với `FEWSHOT=3` chỉ kho của người dùng (`eval_out/M0_fewshot3.json`, `M1_fewshot3_distill.json`) | **Không tác dụng**: M0 thắng 11, M1 thắng 8, hoà 41, p = 0,648. Chỉ số gần như nhau (hỏi cuối 26% -> 28%, dài 81 -> 78). Hai bản trả lời gần giống nhau ở đa số đoạn; lỗi hiểu sai của bản 4B (không biết "Lớp học ám sát", nhận dịch hộ, lạc ý ở lượt 2–3) vẫn còn. Ví dụ giọng không truyền được khả năng hiểu ý. `FEWSHOT_EXTRA` để trống. **Quyết định 2026-11-15: dừng chưng cất, giữ Gemma 4B trên máy** (Gemma 26B hơn rõ nhưng ~14 giây/câu qua API; fine-tune trên dữ liệu chưng cất chưa thử) |

Chạy thử nghiệm H (PowerShell, mỗi lệnh ~6 phút, RAM trống ≥ 3 GB):

```
$env:FEWSHOT="0"; python eval_turns.py sinh 60     # bản hiện tại
$env:FEWSHOT="3"; python eval_turns.py sinh 60     # bản có ví dụ giọng
python eval_turns.py chiso <file 0> <file 3>       # lọc trước: hỏi cuối, độ dài so với câu anh viết
python eval_turns.py web <file 0> <file 3>         # so mù
ollama stop gemma4:e4b
```

Bài học: (1) câu ví dụ trong persona bị model chép; (2) thói quen (cười cuối câu, hỏi lại) persona không sửa được, phải lọc bằng code hoặc fine-tune; (3) fine-tune với vài trăm hội thoại làm model 4B hiểu ý kém đi, cả ba lần.

## Các file chính

| File | Vai trò |
|---|---|
| [ellie_web.py](ellie_web.py), [ui/index.html](ui/index.html), `ui/ellie.vrm` | Giao diện web + nhân vật 3D |
| [chatbot.py](chatbot.py) | Gọi Ollama, persona, lớp an toàn vào/ra, bộ lọc, chat terminal |
| [memory.py](memory.py) | Bộ nhớ SQLite (`ellie_memory.db`) |
| [persona.md](persona.md), [crisis.json](crisis.json), [safety_cases.json](safety_cases.json) | Persona; cấu hình và bộ test an toàn |
| [bench.py](bench.py) | Đo hiệu năng |
| [persona_data.txt](persona_data.txt), [prepare_data.py](prepare_data.py) | Dữ liệu nhân vật và pipeline train |
| [eval_turns.py](eval_turns.py), [eval_set.json](eval_set.json), `eval_out/` | Đánh giá (kết quả cũ trong `eval_out/cu/`) |
| [baselines/](baselines/), [experiments/](experiments/) | Cấu hình baseline đóng băng; persona các thử nghiệm |
| `models/` | Modelfile để tạo lại model khi train lại (GGUF đã xoá; Ollama chỉ còn `gemma4:e4b`) |
