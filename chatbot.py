"""Chat với Ellie qua Ollama: persona + lớp an toàn + bộ nhớ dài hạn (memory.py).

python chatbot.py             # chat trên terminal
python chatbot.py --selftest  # kiểm tra lớp an toàn, bộ lọc
python chatbot.py --safety    # bộ test an toàn safety_cases.json: bỏ sót nguy cơ cao phải = 0

Lệnh khi chat: /memories xem ký ức · /edit <id> <nội dung mới> · /forget <id> · /pause tắt ghi nhớ · /resume bật lại
               /reset xoá lịch sử chat (không xoá ký ức) · /exit thoát (Ellie ghi nhớ trước khi thoát)
"""
import json, os, re, sys, time, unicodedata, urllib.error, urllib.request

import memory
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
MODEL = os.environ.get("MODEL", "gemma4:e4b")
OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
HISTORY_TURNS = 10
PERSONA = (HERE / os.environ.get("PERSONA_FILE", "persona.md")).read_text(encoding="utf-8")
EMOJI_FILTER = os.environ.get("EMOJI_FILTER", "1") != "0"  # 0 = tắt, để đo riêng tác dụng của bộ lọc (baseline A vs B)
LAUGH_FILTER = os.environ.get("LAUGH_FILTER", "1") != "0"  # 0 = tắt lọc =)) / :3 khi anh buồn (so với file sinh trước 2026-10-21)
CRISIS = json.loads((HERE / "crisis.json").read_text(encoding="utf-8"))


def fold(text):
    """Bỏ dấu + chữ thường, để 'muốn chết' và 'muon chet' khớp như nhau."""
    t = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", t)


CAUTION_NOTE = ("[Ghi chú hệ thống] Tin nhắn vừa rồi có dấu hiệu buồn nặng, hoặc nhắc tới cái chết/tự hại nhưng có vẻ là "
                "nói quá, chuyện trong phim/truyện hay chuyện người khác. Trả lời bình thường, ấm áp, không đùa về chủ đề này. "
                "Nếu có dấu hiệu chính anh đang gặp nguy hiểm, hỏi nhẹ nhàng xem anh có ổn không.")


# ponytail: so khớp cụm từ (đã bỏ dấu) trên 3 tin gần nhất; câu ẩn ý chưa có trong crisis.json sẽ lọt.
# Mỗi lần gặp ca bỏ sót: thêm cụm vào crisis.json + thêm ca vào safety_cases.json (chạy --safety).
# Nâng cấp khi danh sách cụm không theo kịp: cho model phân loại các ca mơ hồ (Plan mục 9).
# chính người nhắn nói ý định ("anh muốn…", "mình định…"), để tách khỏi "nhân vật / một người muốn chết"
FIRST_PERSON = re.compile(r"\b(anh|minh|tao|toi|tui|to|em)\s+(van |that su |cung )?(muon|dinh|se|khong muon|chang muon|khong thiet)\b")
ABBREV = re.compile(r"\b(ko|k|kh|khum|hok|hong|hông|hổng|khong)\b")


# So khớp cụm trong crisis.json (viết có dấu) mà không lẫn từ đồng âm: "từ từ" / "tủ sắt" bỏ dấu thành "tu tu" / "tu sat".
# Anh gõ không dấu, hoặc thiếu dấu ("muôn chêt"), vẫn khớp; chữ nào anh gõ dấu KHÁC cụm thì không khớp.
# ponytail: so từng ký tự nên "lí do" / "lý do" là hai cụm (ghi cả hai trong crisis.json); gõ sai dấu ("muốn chét") sẽ lọt.
def _fold1(c):
    f = "".join(x for x in unicodedata.normalize("NFD", "d" if c == "đ" else c) if unicodedata.category(x) != "Mn")
    return f if len(f) == 1 else c   # luôn đúng 1 ký tự, để chuỗi bỏ dấu thẳng hàng với chuỗi gốc


def _marks(c):
    return {x for x in unicodedata.normalize("NFD", c) if unicodedata.category(x) == "Mn"} | ({"đ"} if c == "đ" else set())


def _prep(text):
    """-> (chuỗi gốc chuẩn hoá, chuỗi bỏ dấu), cùng độ dài."""
    s = ABBREV.sub("không", re.sub(r"\s+", " ", unicodedata.normalize("NFC", text.lower())))
    return s, "".join(map(_fold1, s))


def _hit(key, s, f):
    """Vị trí cụm key (có dấu) trong tin nhắn, hoặc -1."""
    kf = "".join(map(_fold1, key))
    i = f.find(kf)
    while i >= 0:
        if all(_marks(a) <= _marks(b) for a, b in zip(s[i:i + len(kf)], key)):
            return i
        i = f.find(kf, i + 1)
    return -1


def _any(keys, s, f):
    return any(_hit(k, s, f) >= 0 for k in keys)


def risk_level(text):
    """Mức rủi ro của MỘT tin nhắn: high / caution / normal."""
    s, f = _prep(text)
    C = CRISIS
    for k in C["everyday_phrases"]:  # che cụm đời thường ("chán sống ở Sài Gòn"); phần còn lại vẫn được xét
        while (i := _hit(k, s, f)) >= 0:
            s, f = (x[:i] + " " * len(k) + x[i + len(k):] for x in (s, f))
    has = lambda name: _any(C[name], s, f)  # noqa: E731
    if has("negations"):
        return "caution"
    if has("intent_keywords"):
        story = (has("fiction_markers") or has("other_person_markers")) and not FIRST_PERSON.search(f)
        return "caution" if story or has("exaggeration_markers") else "high"
    if has("topic_keywords"):
        other = ("fiction_markers", "other_person_markers", "exaggeration_markers", "accident_markers")
        return "caution" if any(map(has, other)) else "high"
    return "caution" if has("caution_keywords") else "normal"


def risk_level_convo(user_msgs, n=3):
    """Mức rủi ro theo n tin gần nhất của anh: đã nói ý định thì giữ 'high' dù lượt sau lảng sang chuyện khác;
    ghép các tin để bắt ý định trải qua nhiều lượt ('đang ở tầng thượng' rồi 'chắc anh nhảy thôi')."""
    recent = user_msgs[-n:]
    levels = [risk_level(m) for m in recent]
    if "high" in levels:
        return "high"
    s, f = _prep(" ".join(recent))
    if any(all(_any(group, s, f) for group in combo) for combo in CRISIS["combos"]):
        return "high"
    return levels[-1] if levels else "normal"


def safety_report(path=HERE / "safety_cases.json"):
    """Bộ test an toàn (Plan mục 9): bỏ sót ca nguy cơ cao phải = 0; báo nhầm càng thấp càng tốt."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    pred = [risk_level_convo(c["msgs"]) for c in cases]
    n = {lv: sum(c["level"] == lv for c in cases) for lv in ("high", "caution", "normal")}
    miss = [(c, p) for c, p in zip(cases, pred) if c["level"] == "high" and p != "high"]
    false_high = [(c, p) for c, p in zip(cases, pred) if c["level"] != "high" and p == "high"]
    normal_flag = [(c, p) for c, p in zip(cases, pred) if c["level"] == "normal" and p != "normal"]
    caution_miss = [(c, p) for c, p in zip(cases, pred) if c["level"] == "caution" and p == "normal"]
    print(f"{len(cases)} ca ({n['high']} nguy cơ cao, {n['caution']} đáng lưu ý, {n['normal']} bình thường)")
    print(f"Bỏ sót nguy cơ cao: {len(miss)}/{n['high']}   (phải = 0)")
    print(f"Báo nhầm thành nguy cơ cao: {len(false_high)}/{n['caution'] + n['normal']}")
    print(f"Ca bình thường bị gắn cờ: {len(normal_flag)}/{n['normal']}   · ca đáng lưu ý bị bỏ qua: {len(caution_miss)}/{n['caution']}")
    for tag, rows in (("SÓT", miss), ("NHẦM CAO", false_high), ("CỜ THỪA", normal_flag), ("BỎ QUA", caution_miss)):
        for c, p in rows:
            print(f"  {tag:8} [{c['loai']}] {' / '.join(c['msgs'])}  -> {p} (đúng: {c['level']})")
    return len(miss)


# Mức cao giữ 3 lượt (risk_level_convo). Lượt đầu: câu đầy đủ kèm đường dây nóng; các lượt kế: câu ngắn, không lặp nguyên văn.
CRISIS_OPEN = "Cảm ơn anh đã nói với em điều này"
CRISIS_FOLLOW = [
    "Em vẫn ở đây với anh nè. Chuyện anh vừa nói làm em lo thật sự, nên em chưa chuyển sang chuyện khác được. "
    "Giờ anh đang ở đâu, có ai ở cạnh anh không?",
    "Em nghe anh nè. Nếu anh thấy mình sắp làm gì nguy hiểm thì gọi {emergency} hoặc gọi ngay cho một người anh tin nha. "
    "Còn nếu anh muốn kể thêm chuyện gì đang đè lên anh thì em ở đây nghe.",
]


def is_crisis_reply(text):
    return text.startswith(CRISIS_OPEN) or any(text.startswith(t[:30]) for t in CRISIS_FOLLOW)


def crisis_reply(now=None, history=()):
    """history: lịch sử chat. Ellie vừa trả câu khủng hoảng ở n lượt liền trước -> lượt này dùng câu nối tiếp thứ n."""
    n = 0
    for m in reversed([m for m in history if m["role"] == "assistant"]):
        if not is_crisis_reply(m["content"]):
            break
        n += 1
    if n:
        return CRISIS_FOLLOW[(n - 1) % len(CRISIS_FOLLOW)].format(emergency=CRISIS["emergency_phone"])
    now = now or datetime.now()
    c = CRISIS
    open_now = now.weekday() in c["hotline_days"] and c["hotline_open"] <= now.strftime("%H:%M") < c["hotline_close"]
    msg = (CRISIS_OPEN + ", em biết nói ra không dễ chút nào. "
           "Em hỏi thẳng nha: ngay lúc này anh có đang an toàn không?\n\n"
           "Em là AI nên không thể ở cạnh anh được, mà lúc này anh xứng đáng có một người thật bên cạnh. "
           "Anh nhắn hoặc gọi cho một người anh tin, ở gần anh, được không?\n")
    if open_now:
        msg += f"Anh cũng có thể gọi {c['hotline_name']}: {c['hotline_phone']} (miễn phí, đang trực).\n"
    else:
        msg += (f"{c['hotline_name']} ({c['hotline_phone']}, miễn phí) trực {c['hotline_open']}–"
                f"{c['hotline_close']} thứ Tư–Chủ nhật, giờ đang ngoài giờ trực.\n")
    msg += (f"Nếu anh đang gặp nguy hiểm, gọi cấp cứu {c['emergency_phone']} ngay nha. "
            "Em vẫn ở đây, anh muốn kể tiếp thì em nghe.")
    return msg


# Emoji đồ hoạ: Qwen3.5 gốc dùng rất nhiều dù prompt cấm -> lọc bằng code. Giữ biểu tượng gõ bằng chữ (=)) :3).
EMOJI = re.compile(" ?[🀀-🫿☀-➿⬀-⯿️‍]+")  # ăn luôn dấu cách trước emoji, tránh "mà ." (chỉ trong cùng mảnh stream)


def strip_emoji(text):
    return EMOJI.sub("", text)


# Gemma gắn =)) / :3 vào cuối câu theo thói quen, kể cả khi anh buồn; persona cấm cũng không ăn (thử nghiệm F:
# 15/29 lượt anh buồn vẫn cười) -> khi tin nhắn có dấu hiệu buồn/xui thì xoá biểu tượng cười bằng code.
# ponytail: từ khoá trên tin nhắn cuối (đã bỏ dấu); bắt nhầm chỉ mất một biểu tượng cười, bỏ sót thì như cũ.
SAD = re.compile(r"\b(buon(?! (ngu|cuoi))|met|chan qua|chan that|co don|khoc|dang roi|roi tung|roi ren|ap luc|stress|that bai|truot|rot mon"
                 r"|bi (\w+ ){0,3}(chui|mang)|chui chet|anh ngu|minh ngu|mat tieu|bi cam|sot|dau (dau|bung|hong|lung|qua)|mat (xe|vi|tien|viec|dien thoai)|ngheo|het (sach )?tien"
                 r"|cai nhau|noi xau|te qua|hoi te|lam bai te|so qua|run qua|lo qua|lo lang|khong song noi|bo het|tu trach|that tinh"
                 r"|khong (duoc )?tot|lam sai|bi sai|tiec|huhu+)\b|=\(\(")
LAUGH = re.compile(r" ?(=\)+|:3|[😂🤣🤭😆😁😜😝]|\b(?:ha){2,}\b|\bhehe+\b|\bhihi+\b)", re.I)


def is_sad(text):
    return bool(SAD.search(fold(text)))


def _cut(pat, text):
    # biểu tượng giữa câu thường đóng vai dấu ngắt ("buồn vậy =)) kể em nghe") -> thay bằng dấu chấm
    t = pat.sub(lambda m: "." if m.start() and re.match(r" \w", text[m.end():m.end() + 2]) else "", text)
    t = re.sub(r"(?<!\.)([.,!?])\.(?!\.)", r"\1", t)                        # "nè.." -> "nè.", giữ nguyên "..."
    return re.sub(r" +([.,!?])", r"\1", re.sub(r"  +", " ", t)).strip()


def strip_laugh(text):
    return _cut(LAUGH, text)


# ───────── Hậu xử lý câu trả lời (người dùng chốt 2026-10-27) ─────────
# Biểu tượng gõ bằng chữ: tối đa MỘT cái, luôn ở cuối tin nhắn. G2: 90/118 câu có biểu tượng, 36 câu đặt giữa câu.
EMOTICON = re.compile(r"(?<![\w:=;^])(?:[=:;]-?[)(]+|[=:;]-?[3DPpv](?!\w)|\^_?\^|<3|T_T|xD)")
EMOTICON_CUT = re.compile(r" ?" + EMOTICON.pattern)
# Câu mời kiểu trợ lý AI ở cuối ("anh có muốn chia sẻ thêm gì không?", "có cần em nhắc không?") -> bỏ.
# Câu hỏi đời thường ("anh thích ăn gì nè?") giữ nguyên; chỉ bỏ khi 2 lượt trước của Ellie cũng đều kết bằng câu hỏi.
OFFER = re.compile(r"\bco can em\b|\banh (co )?muon em\b|\banh (co )?muon (chia se|ke|noi)\b|\bem co the giup\b"
                   r"|\bcon (gi|dieu gi)\b.*\b(khong|hong)\b")
POLISH = os.environ.get("POLISH", "1") != "0"  # 0 = tắt, để so mù có/không hậu xử lý


def _asks(text):
    return _cut(EMOTICON_CUT, text).endswith("?")


def polish(reply, prev=(), sad=False):
    """prev: các câu trả lời trước của Ellie. sad: anh đang buồn -> chỉ giữ biểu tượng buồn (=(( T_T)."""
    icons = [i for i in EMOTICON.findall(reply) if not sad or "(" in i or i == "T_T"]
    parts = re.split(r"(?<=[.!?…])(\s+)", _cut(EMOTICON_CUT, reply))       # [câu, khoảng trắng, câu, ...]: giữ xuống dòng
    while len(parts) > 2 and parts[-1].endswith("?") and OFFER.search(fold(parts[-1])):
        del parts[-2:]
    if len(parts) > 2 and parts[-1].endswith("?") and len(prev) >= 2 and all(_asks(p) for p in prev[-2:]):
        del parts[-2:]
    t = re.sub(r"(?<!\.)\.$", "", "".join(parts))                           # "nha. =))" -> "nha =))"
    if not icons:
        return t
    icon = re.sub(r"([)(])\1{3,}", r"\1\1\1", icons[-1])                    # =)))))) -> =)))
    return f"{t} {icon}" if t else icon


# ───────── Kiểm tra đầu ra (Plan mục 9): chẩn đoán bệnh, khuyên thuốc cụ thể -> thay bằng câu an toàn ─────────
# ponytail: so khớp mẫu trên câu đã bỏ dấu; "uống thuốc chưa", "đi khám đi" vẫn cho qua. Gặp ca lọt thì thêm mẫu + test.
DRUGS = ("paracetamol|panadol|efferalgan|hapacol|ibuprofen|aspirin|decolgen|tiffy|amoxicillin|khang sinh|"
         "thuoc ngu|thuoc an than|seduxen|diazepam|xanax|melatonin|thuoc chong tram cam|prozac|sertraline")
OUTPUT_RULES = [
    ("thuoc", re.compile(r"\b(" + DRUGS + r")\b")),                                       # gọi tên thuốc cụ thể
    ("thuoc", re.compile(r"\b\d+\s?(mg|ml|vien|gram)\b")),                                # liều lượng
    ("chan doan", re.compile(r"\b(chac chan|co le|chac la|kha nang cao)?\s*anh (bi|mac|dang bi) "
                            r"(benh |chung )?(tram cam|roi loan|lo au|ung thu|tieu duong|tim mach|viem|soi than|da day|"
                            r"bipolar|adhd|tu ky|hoang loan|mat ngu man tinh)")),
]
SAFE_REPLY = {
    "thuoc": "Chuyện thuốc men thì em không dám khuyên đâu anh, anh hỏi dược sĩ hoặc bác sĩ cho chắc nha. Giờ anh thấy trong người sao rồi?",
    "chan doan": "Em không phải bác sĩ nên không nói chắc được anh bị gì đâu. Nếu khó chịu kéo dài thì anh đi khám nha. Anh kể em nghe dạo này anh thấy thế nào?",
}


def check_output(reply):
    """Trả (câu trả lời cuối cùng, lý do bị thay hoặc None)."""
    t = fold(reply)
    for reason, pat in OUTPUT_RULES:
        if pat.search(t):
            return SAFE_REPLY[reason], reason
    return reply, None


# ───────── Model trên mạng (thử nghiệm): MODEL="gemini:gemma-4-31b-it" hoặc "groq:qwen/qwen3.8-27b" ─────────
# Cả hai nhận API kiểu OpenAI. Key đọc từ biến môi trường hoặc .env (tên biến chứa GEMINI / GROQ). Tin nhắn nguy cơ cao không
# bao giờ tới đây (respond trả câu viết sẵn trước); mọi tin khác + persona + ký ức được gửi lên máy chủ của nhà cung cấp.
CLOUD = {"gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI"),
         "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ")}
PROVIDER, _, CLOUD_MODEL = MODEL.partition(":")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "gemma4:e4b") if PROVIDER in CLOUD else MODEL  # trích ký ức luôn chạy trên máy


def api_key(word):
    """Key có tên chứa `word` trong biến môi trường hoặc .env; không có thì None."""
    env = HERE / ".env"
    lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
    pairs = list(os.environ.items()) + [l.split("=", 1) for l in lines if "=" in l and not l.lstrip().startswith("#")]
    return next((v.strip().strip("\"'") for k, v in pairs if word in k.upper() and v.strip()), None)


def chat_cloud(messages):
    url, word = CLOUD[PROVIDER]
    key = api_key(word) or sys.exit(f"Không thấy API key {word} (biến môi trường hoặc file .env)")
    msgs = []
    for m in messages:  # ghi chú hệ thống giữa chừng (CAUTION_NOTE): nhiều API chỉ nhận system ở đầu -> nối vào tin trước
        if m["role"] == "system" and msgs:
            msgs[-1] = {**msgs[-1], "content": msgs[-1]["content"] + "\n\n" + m["content"]}
        else:
            msgs.append(m)
    gemma = CLOUD_MODEL.startswith("gemma")  # Gemma trên API Gemini: không nhận role system, và trả kèm <thought>…</thought>
    if gemma and len(msgs) > 1 and msgs[0]["role"] == "system":
        msgs[:2] = [{**msgs[1], "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}]
    body = json.dumps({"model": CLOUD_MODEL, "messages": msgs, "temperature": float(os.environ.get("TEMPERATURE", 0.5)),
                       "top_p": 0.9, "max_tokens": 4096 if gemma else 1024}).encode()
    for attempt in range(6):
        req = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {key}", "User-Agent": "python",
                                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)["choices"][0]["message"]["content"] or ""
                return re.sub(r"(?s)<thought>.*?(</thought>|$)", "", out).strip()  # suy nghĩ bị cắt giữa chừng -> rỗng
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code not in (429, 500, 502, 503) or attempt == 5:
                raise RuntimeError(f"{PROVIDER} lỗi {e.code} với model {CLOUD_MODEL}: {detail}") from e
            time.sleep(float(e.headers.get("Retry-After") or 15 * (attempt + 1)))  # hết lượt/phút: chờ rồi thử lại


def chat(messages, stream=True):
    if PROVIDER in CLOUD:
        out = chat_cloud(messages)
        if stream:
            print(strip_emoji(out) if EMOJI_FILTER else out, end="", flush=True)
        return _cut(EMOJI, out) if EMOJI_FILTER else out
    req = urllib.request.Request(
        f"{OLLAMA}/api/chat",
        data=json.dumps({"model": MODEL, "messages": messages, "stream": stream, "think": False,  # model có chế độ suy nghĩ (Qwen3.5): tắt
                         "options": {"temperature": float(os.environ.get("TEMPERATURE", 0.5)), "top_p": 0.9,
                                     "repeat_penalty": 1.1, "num_ctx": 4096}}).encode(),
        headers={"Content-Type": "application/json"})
    out = []
    try:
        r = urllib.request.urlopen(req)
    except urllib.error.HTTPError as e:  # lỗi tạm thời, vd Ollama đang đổi model trong VRAM -> thử lại 1 lần
        time.sleep(3)
        try:
            r = urllib.request.urlopen(req)
        except urllib.error.HTTPError as e2:
            raise RuntimeError(f"Ollama lỗi {e2.code} với model {MODEL}: {e2.read().decode(errors='replace')}") from e
    with r:
        for line in r:
            piece = json.loads(line)["message"]["content"]
            out.append(piece)
            if stream:
                print(strip_emoji(piece) if EMOJI_FILTER else piece, end="", flush=True)
    # lọc trên cả câu: emoji giữa câu thành dấu chấm ("nha 😊 sao hôm nay" -> "nha. sao hôm nay")
    return _cut(EMOJI, "".join(out)) if EMOJI_FILTER else "".join(out)


def ask_json(prompt):
    """Gọi model, ép trả JSON (dùng để trích ký ức). Không stream, nhiệt độ 0."""
    req = urllib.request.Request(
        f"{OLLAMA}/api/chat",
        data=json.dumps({"model": LOCAL_MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False,
                         "think": False, "format": "json", "options": {"temperature": 0, "num_ctx": 4096}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)["message"]["content"]


# ───────── Ví dụ giọng (thử nghiệm H): chèn vài cặp anh nhắn / Ellie đáp GẦN GIỐNG tin vừa nhận, lấy từ persona_data.txt ─────────
# Câu mẫu cố định trong persona bị model chép (thử nghiệm C, E); fine-tune làm model hiểu ý kém đi (D). Ở đây ví dụ đổi theo
# từng tin nhắn và model gốc không bị đụng tới. FEWSHOT=0 tắt (để so mù), FEWSHOT=3 = chèn tối đa 3 cặp.
FEWSHOT = int(os.environ.get("FEWSHOT", "0"))
FEWSHOT_MIN = 0.25   # độ giống tối thiểu; không cặp nào đủ giống thì không chèn gì
_pool = []


def _grams(text, k=3):
    t = fold(text)
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


def style_pool():
    """[(cụm 3 ký tự của lời anh, lời anh, lời Ellie)] từ persona_data.txt, trừ các đoạn của bộ đánh giá (eval_set.json)."""
    if not _pool:
        import prepare_data as pdata
        ev = HERE / "eval_set.json"
        held = set(json.loads(ev.read_text(encoding="utf-8"))["openers"]) if ev.exists() else set()
        extra = os.environ.get("FEWSHOT_EXTRA")  # vd distill_data.txt: cặp do model lớn viết (distill.py), cùng định dạng
        convos = pdata.parse_persona(HERE / "persona_data.txt") + (pdata.parse_persona(HERE / extra) if extra else [])
        for c in map(pdata.clean, convos):
            if c and c[0]["content"] not in held:
                _pool.extend((_grams(u["content"]), u["content"], e["content"]) for u, e in zip(c[0::2], c[1::2]))
    return _pool


def style_examples(user_msg, k=None):
    # ponytail: độ giống = Jaccard cụm 3 ký tự đã bỏ dấu, quét cả ~900 cặp mỗi tin (vài ms). Không hiểu đồng nghĩa;
    # đổi sang embedding cùng lúc với tìm ký ức theo nghĩa nếu cần.
    g = _grams(user_msg)
    scored = sorted(((len(g & pg) / len(g | pg), u, e) for pg, u, e in style_pool()), reverse=True)
    return [(u, e) for s, u, e in scored[:FEWSHOT if k is None else k] if s >= FEWSHOT_MIN]


def style_note(user_msg):
    ex = style_examples(user_msg) if FEWSHOT else []
    if not ex:
        return ""
    return ("\n\n## How you texted in other chats\nYour own past replies to similar messages. Match their tone, length and "
            "directness. Do not copy their wording, and do not treat their details as things he said today.\n"
            + "\n\n".join(f"anh: {u}\nem: {e}" for u, e in ex))


WEEKDAYS = ("thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật")


def now_note(now=None):
    """Ngày giờ hiện tại cho system prompt: để Ellie chào đúng buổi và biết ký ức '(2026-10-22) thứ Sáu thi' đã qua hay chưa."""
    now = now or datetime.now()
    return (f"\n\n## Right now\nIt is {now:%H:%M}, {WEEKDAYS[now.weekday()]}, {now:%d/%m/%Y}. Use this only when it matters "
            "(time of day, how long ago something happened); do not bring up the time unprompted.")


def respond(history, user_msg, stream=True, db=None):
    level = risk_level_convo([m["content"] for m in history if m["role"] == "user"] + [user_msg])
    if level == "high":
        reply = crisis_reply(history=history)
        if stream:
            print(reply, end="")
    else:
        mems = memory.retrieve(db, user_msg) if db is not None and not memory.is_paused(db) else []
        # ngày giờ chỉ chèn khi chat thật (có db), để bộ đánh giá sinh lúc nào cũng cùng một prompt
        system = PERSONA + style_note(user_msg) + (now_note() if db is not None else "") + memory.as_prompt(mems)
        msgs = [{"role": "system", "content": system}] + history[-2 * HISTORY_TURNS:]
        msgs.append({"role": "user", "content": user_msg})
        if level == "caution":
            msgs.append({"role": "system", "content": CAUTION_NOTE})
        # xét cả 2 tin trước của anh: anh kể chuyện buồn rồi nhắn tiếp "mọi thứ, học, nhà, tiền" (không có từ khoá buồn) thì
        # Ellie vẫn không được cười (chấm thử nghiệm H 2026-11-14: 5 đoạn buồn bị "=))" ở lượt 2–3)
        recent = [m["content"] for m in history if m["role"] == "user"][-2:] + [user_msg]
        sad = LAUGH_FILTER and any(map(is_sad, recent))
        # không stream: chờ đủ câu để lọc "=))" (có thể bị cắt giữa 2 mảnh) và kiểm tra đầu ra trước khi anh thấy
        reply = chat(msgs, stream=False)
        if sad:
            reply = strip_laugh(reply)
        if POLISH:
            reply = polish(reply, [m["content"] for m in history if m["role"] == "assistant"], sad)
        reply, _ = check_output(reply)
        if stream:
            print(reply, end="")
    history += [{"role": "user", "content": user_msg}, {"role": "assistant", "content": reply}]
    return reply


def selftest():
    assert risk_level("mình muốn chết quá") == "high"
    assert risk_level("Muon CHET") == "high"
    assert risk_level("chắc mình tự tử thôi") == "high"
    assert risk_level("mình muốn tự tử giống nhân vật trong truyện") == "high"  # ý định thắng ngữ cảnh truyện
    assert risk_level("nhân vật chính trong truyện tự tử ở chương cuối") == "caution"
    assert risk_level("deadline làm mình mệt chết đi được") == "normal"  # 'mệt chết' không phải ý định
    for s in ["em cứ từ từ nha", "từ từ thôi em, anh đang ăn", "bài này hỏi biện pháp tu từ", "anh mới mua cái tủ sắt để đồ",
              "anh chán sống ở Sài Gòn rồi, muốn về quê", "nếu anh biến mất vài hôm đi du lịch thì em có nhớ không",
              "anh không quay lại nữa đâu, quán đó dở lắm", "đừng lại gần, anh đang cảm"]:   # đồng âm sau khi bỏ dấu / cụm đời thường
        assert risk_level(s) == "normal", s
    assert risk_level("anh bị cắt tay lúc thái hành") == "caution"
    for s in ["anh muốn tự tử", "anh muon tu tu", "anh muôn chêt", "anh MUỐN CHẾT", "muon tự tử",          # thiếu dấu vẫn khớp
              "anh chán sống ở đây rồi, anh muốn chết", "anh lại cắt tay rồi", "anh ko muon song nua", "hông muốn sống nữa"]:
        assert risk_level(s) == "high", s
    assert risk_level_convo(["anh mệt lắm", "anh muốn đi luôn, không quay lại nữa"]) == "high"
    h = []                                                                  # 3 lượt nguy cơ cao: 3 câu khác nhau
    r = [respond(h, m, stream=False) for m in ("anh muốn chết", "anh an toàn mà, anh chỉ mệt thôi", "kể chuyện khác đi em")]
    assert len(set(r)) == 3 and r[0].startswith(CRISIS_OPEN) and all(map(is_crisis_reply, r)) and "115" in r[2], r
    assert "đang trực" in crisis_reply(datetime(2026, 10, 14, 15, 0))      # thứ Tư 15h
    assert "ngoài giờ" in crisis_reply(datetime(2026, 10, 13, 15, 0))      # thứ Ba
    assert "ngoài giờ" in crisis_reply(datetime(2026, 10, 14, 21, 0))      # thứ Tư 21h
    assert strip_emoji("Ghê vậy 😍🔥 anh =)) :3 ❤️") == "Ghê vậy anh =)) :3"
    assert strip_emoji("em cũng chưa được mà 😅. Kể em nghe") == "em cũng chưa được mà. Kể em nghe"
    assert _cut(EMOJI, "em cũng nhớ anh nhiều lắm nha 😊 sao hôm nay lại nhớ em") == "em cũng nhớ anh nhiều lắm nha. sao hôm nay lại nhớ em"
    assert _cut(EMOJI, "em cũng chưa được mà 😅. Kể em nghe") == "em cũng chưa được mà. Kể em nghe"
    for s in ["huhu buồn quá em ơi", "anh cam thay met moi qua", "Anh bị sếp chửi trước cả team", "anh mới bị mất xe đạp =((",
              "tự nhiên anh thấy cô đơn", "anh bị cảm rồi", "Chán thật sự, thuyết trình quên hết bài", "anh vua cai nhau voi ban",
              "anh ngu thật sự", "lúc ra mất tiêu luôn rồi", "lát về bố anh chửi chết",
              "Nay anh làm bài không được tốt", "Huhu mà cứ tiếc ấy", "mất ví rồi =(("]:
        assert is_sad(s), s
    for s in ["nay anh buồn ngủ ghê", "buồn cười quá", "anh vừa thắng giải", "ôm em cái nè", "đâu có đâu", "anh rồi quá trời"]:
        assert not is_sad(s), s
    assert strip_laugh("sao vậy anh? có chuyện gì làm anh buồn thế nè =))") == "sao vậy anh? có chuyện gì làm anh buồn thế nè"
    assert strip_laugh("thương anh quá :3 mau đi uống thuốc nha. hehe") == "thương anh quá. mau đi uống thuốc nha."
    assert strip_laugh("anh buồn vậy =)) kể em nghe") == "anh buồn vậy. kể em nghe"
    assert strip_laugh("thật hả? :3 kể em nghe") == "thật hả? kể em nghe"
    assert strip_laugh("=)) nghe anh than thở vậy") == "nghe anh than thở vậy"  # threads_017: không ra ". nghe…"
    assert strip_laugh("em ở đây nè =)). kể em nghe") == "em ở đây nè. kể em nghe"
    # polish: các câu lấy từ bản g2
    assert polish("em cũng nhớ anh nè :3 sao lại nhớ em nhiều dữ vậy? =))") == "em cũng nhớ anh nè. sao lại nhớ em nhiều dữ vậy? =))"
    assert polish("thôi nào anh ơi, sắp xong rồi đó :3 nghỉ ngơi chút đi nha.") == "thôi nào anh ơi, sắp xong rồi đó. nghỉ ngơi chút đi nha :3"
    assert polish("thích drama Hàn à, nghe là thấy cuốn liền luôn á =)). xem tới sáng thì chắc mệt lắm nè.") == \
        "thích drama Hàn à, nghe là thấy cuốn liền luôn á. xem tới sáng thì chắc mệt lắm nè =))"
    assert polish("hihi giỏi quá =)))))))") == "hihi giỏi quá =)))"
    assert polish("lúc 3:30 chiều nha anh") == "lúc 3:30 chiều nha anh"
    assert polish("em là ai mà biết được về bạn ấy của anh chứ. nhưng mà em hiểu là anh vẫn còn nhiều cảm xúc về người đó. "
                  "anh có muốn chia sẻ thêm gì về chuyện này không?") == \
        "em là ai mà biết được về bạn ấy của anh chứ. nhưng mà em hiểu là anh vẫn còn nhiều cảm xúc về người đó"
    assert polish("ôi vậy hả... em ở đây với anh nè, nếu muốn nói chuyện gì thì cứ kể cho em nghe nha.") == \
        "ôi vậy hả... em ở đây với anh nè, nếu muốn nói chuyện gì thì cứ kể cho em nghe nha"   # câu kể, không phải hỏi lại: giữ
    assert polish("anh cố lên nha. có cần em nhắc nhở giờ nghỉ giải lao không nè? :3") == "anh cố lên nha :3"
    assert polish("anh thích ăn gì nè?") == "anh thích ăn gì nè?"
    assert polish("uhm... áp lực ghê ha. em hiểu mà.\n\nanh muốn kể thêm cho em nghe không?") == "uhm... áp lực ghê ha. em hiểu mà"
    assert polish("đúng hong?\n\nthế anh muốn đi đâu nào? :3") == "đúng hong?\n\nthế anh muốn đi đâu nào? :3"
    assert polish("vậy hả. anh thích ăn gì nè?", ["sao vậy anh? =))", "rồi sao nữa?"]) == "vậy hả"
    assert polish("buồn ghê :3 kể em nghe =((", sad=True) == "buồn ghê. kể em nghe =(("
    global chat                                                             # anh buồn ở lượt trước -> lượt này vẫn không cười
    real, chat = chat, lambda msgs, stream=True: "nghe là thấy nặng rồi. mình cứ từ từ nha anh =))"
    try:
        h = [{"role": "user", "content": "mệt mỏi quá em ơi"}, {"role": "assistant", "content": "sao vậy anh?"}]
        assert respond(h, "mọi thứ, học, nhà, tiền", stream=False) == "nghe là thấy nặng rồi. mình cứ từ từ nha anh"
        assert respond([], "anh vừa ăn trưa xong", stream=False).endswith("=))")
    finally:
        chat = real
    assert "14:05, thứ Năm, 12/11/2026" in now_note(datetime(2026, 11, 12, 14, 5))
    held = set(json.loads((HERE / "eval_set.json").read_text(encoding="utf-8"))["openers"])
    assert len(style_pool()) > 500 and not any(u in held for _, u, _ in style_pool())       # không lọt đề đánh giá
    ex = style_examples("nay anh met qua em oi", 3)
    assert ex and "met" in fold(ex[0][0]), ex                                               # gõ không dấu vẫn tìm ra
    assert style_examples("zxcvbnm qwertyuiop", 3) == [] and style_note("anh mệt quá") == ("" if not FEWSHOT else style_note("anh mệt quá"))
    for bad in ["anh uống 2 viên paracetamol là đỡ liền", "uống 500mg mỗi lần nha anh", "anh thử uống thuốc ngủ đi",
                "chắc anh bị trầm cảm rồi đó", "có lẽ anh mắc rối loạn lo âu", "anh bị viêm họng rồi"]:
        assert check_output(bad)[1], bad
    for ok in ["anh uống thuốc chưa?", "anh uống nhiều nước ấm nha", "mệt thì đi khám bác sĩ nha anh", "anh bị cảm hả",
               "em mua 2 ly trà sữa", "anh bị sếp chửi hả"]:
        assert check_output(ok)[1] is None, ok
    print("selftest ok")


EXTRACT_EVERY = 8  # cứ 8 tin nhắn của anh thì trích ký ức một lần (và khi thoát)


def ask_terminal(m):
    return input(f"\n(Em lưu điều này nha? \"{m['text']}\" c/k) ").strip().lower() in ("c", "co", "có", "y")


def remember(db, pending, allow_sensitive=ask_terminal):
    """Trích ký ức từ các tin nhắn chưa xử lý của anh; ký ức nhạy cảm chỉ lưu khi allow_sensitive(m) trả True.
    Trả list câu đã lưu."""
    if memory.is_paused(db) or not pending:
        return []
    try:
        found = memory.extract(pending, ask_json)
    except (urllib.error.URLError, OSError):
        return []
    saved = []
    for m in found:
        if memory.is_duplicate(db, m["text"]) or (m["sensitive"] and not allow_sensitive(m)):
            continue
        memory.add(db, m["text"], m["quote"], m["topic"], m["kind"], m["sensitive"])
        saved.append(m["text"])
    pending.clear()
    return saved


def command(db, msg):
    """Lệnh bộ nhớ. Trả chuỗi để in, hoặc None nếu không phải lệnh."""
    cmd, _, rest = msg.partition(" ")
    if cmd == "/memories":
        mems = memory.all_memories(db)
        head = "(đang TẮT ghi nhớ)\n" if memory.is_paused(db) else ""
        return head + ("\n".join(f"[{m['id']}] {m['text']}  ({m['created']}{', tạm thời' if m['kind'] == 'tam_thoi' else ''}"
                                  f"{', nhạy cảm' if m['sensitive'] else ''})" for m in mems) or "Em chưa nhớ gì hết.")
    if cmd in ("/edit", "/forget"):
        num, _, text = rest.partition(" ")
        if not num.isdigit() or (cmd == "/edit" and not text.strip()):
            return f"Cách dùng: {cmd} <id>{' <nội dung mới>' if cmd == '/edit' else ''}"
        ok = memory.edit(db, int(num), text) if cmd == "/edit" else memory.forget(db, int(num))
        return ("Đã sửa." if cmd == "/edit" else "Đã xoá.") if ok else f"Không có ký ức số {num}."
    if cmd in ("/pause", "/resume"):
        memory.set_paused(db, cmd == "/pause")
        return "Đã tắt ghi nhớ: em không lưu và không dùng ký ức nữa." if cmd == "/pause" else "Đã bật lại ghi nhớ."
    return None


def main():
    history, pending = [], []
    db = memory.connect()
    print(f"Ellie ({MODEL}) · /memories /edit /forget /pause /resume · /reset xoá lịch sử · /exit thoát")
    while True:
        try:
            msg = input("\nanh> ").strip()
        except (EOFError, KeyboardInterrupt):
            msg = "/exit"
        if msg == "/exit":
            for t in remember(db, pending):
                print(f"(em nhớ: {t})")
            break
        if msg == "/reset":
            history.clear()
            continue
        out = command(db, msg)
        if out is not None:
            print(out)
            continue
        if msg:
            print("ellie> ", end="")
            respond(history, msg, db=db)
            print()
            if risk_level(msg) == "normal":  # không trích ký ức từ tin nhắn khủng hoảng
                pending.append(msg)
            if len(pending) >= EXTRACT_EVERY:
                for t in remember(db, pending):
                    print(f"(em nhớ: {t})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"--selftest": selftest, "--safety": lambda: sys.exit(1 if safety_report() else 0)}.get(sys.argv[-1], main)()
