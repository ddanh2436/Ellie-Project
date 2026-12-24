"""Bộ nhớ dài hạn của Ellie (Plan mục 8): SQLite trên máy, xem/sửa/xoá được.

Quy trình: (1) trích điều anh NÓI RÕ, không suy diễn -> (2) phân loại bền vững/tạm thời, nhạy cảm -> (3) lưu kèm ngày,
câu gốc, chủ đề; tạm thời có hạn dùng -> (4) mỗi tin nhắn chèn tối đa 3 ký ức liên quan, ~300 token; không đủ liên quan
thì không chèn gì. Ký ức nhạy cảm phải được anh đồng ý mới lưu (hàm gọi quyết định cách hỏi).

python memory.py --selftest   # kiểm tra logic (không cần model)
python memory.py --eval       # test trí nhớ với model thật, trên file tạm
"""
import json, re, sqlite3, unicodedata
from datetime import date, timedelta
from pathlib import Path

DB = Path(__file__).parent / "ellie_memory.db"
MAX_CHARS = 600         # ~300 token tiếng Việt
TEMP_DAYS = 14          # ký ức tạm thời ("tuần này thi") hết hạn sau 14 ngày
MIN_OVERLAP = 1         # số từ khoá chung (>= 3 chữ cái) tối thiểu để coi là liên quan
# ponytail: so khớp từ khoá giữ dấu (bỏ dấu chỉ khi anh nhắn không dấu), không hiểu đồng nghĩa ("thi" vs "kiểm tra").
# Gõ không dấu thì "thi" (thi cử) trùng "thì" (bị bỏ qua): giới hạn đã biết, tìm kiếm ngữ nghĩa sẽ sửa được.
# Thêm tìm kiếm ngữ nghĩa (Qwen3-Embedding + ChromaDB, Plan mục 8) khi test trí nhớ cho thấy bỏ sót nhiều.
STOP = set("""anh em a e minh la va thi ma cua co khong ko k hong duoc dc roi r nay nha ne nhe a oi ơi voi cho de
di den o tai vi nen cung con hay rat lam qua the vay z gi sao nao dang da se bi cai mot nhung cac nhieu it
toi hom ngay mai qua luc khi nhu nay do day kia
thich hoc ban choi muon biet thay nguoi chuyen moi vua nhat nua thoi luon""".split())

# Cùng danh sách nhưng giữ dấu: tin nhắn có dấu thì "thi" (thi cử) không bị loại như "thì".
STOP_MARKED = set("""anh em mình là và thì mà của có không ko được đc rồi này nha nè nhé à ơi với cho để đi đến ở tại vì nên
cũng còn hay rất làm quá thế vậy gì sao nào đang đã sẽ bị cái một những các nhiều ít tôi hôm ngày mai qua lúc khi như nay
đó đây kia hông hong
thích học bạn chơi muốn biết thấy người chuyện mới vừa nhất nữa thôi luôn""".split())
# Dòng cuối của hai danh sách: động từ / từ chung có trong hầu hết ký ức ("Anh thích…", "Anh học…"). Trùng mỗi từ đó mà chèn
# thì "anh thích em lắm" kéo ra "Anh thích ăn bún bò Huế".

EXTRACT_PROMPT = """Đọc các tin nhắn của "anh" (người dùng) dưới đây và trích những điều anh NÓI RÕ về bản thân mình đáng nhớ lâu dài
(tên, sở thích, ngành học, công việc, người thân, thú cưng, kế hoạch, sự kiện sắp tới, điều anh thích/ghét).
Quy tắc:
- Chỉ lấy điều anh nói rõ. KHÔNG suy diễn ("tuần này mệt vì deadline" KHÔNG được thành "anh hay kiệt sức").
- Bỏ qua lời chào, cảm xúc thoáng qua, câu hỏi, chuyện vặt không cần nhớ.
- Viết mỗi ký ức thành một câu ngắn ở ngôi thứ ba, bắt đầu bằng "Anh".
- kind: "ben_vung" (sở thích, ngành học, người thân…) hoặc "tam_thoi" (sự kiện trong vài ngày/tuần tới).
- sensitive: true nếu về sức khoẻ, bệnh, tâm lý, tiền bạc, tình dục, tôn giáo, chính trị, chuyện gia đình nặng nề.
- quote: trích nguyên văn câu của anh làm bằng chứng.
Trả về JSON: {{"memories": [{{"text": "...", "quote": "...", "topic": "1-3 từ", "kind": "ben_vung", "sensitive": false}}]}}
Không có gì đáng nhớ thì trả {{"memories": []}}.

Tin nhắn của anh:
{messages}"""


def fold(s):
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def keywords(s, no_marks=False):
    """Từ khoá giữ dấu ("thứ" khác "thú", "thi" khác "thì"); no_marks=True bỏ dấu để so với tin nhắn gõ không dấu."""
    out = set()
    for w in re.findall(r"\w+", s.lower()):
        f = fold(w)
        if len(f) < 3 or (f in STOP if no_marks else w in STOP_MARKED):
            continue
        out.add(f if no_marks else w)
    return out


def typed_without_marks(s):
    return fold(s) == s.lower()


def connect(path=None):
    # path=None đọc memory.DB lúc gọi (không đóng băng lúc import), để test đổi được sang file tạm
    db = sqlite3.connect(path or DB, check_same_thread=False)  # server web gọi từ nhiều luồng (có khoá ở ellie_web.py)
    db.execute("""CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, text TEXT NOT NULL, quote TEXT, topic TEXT,
                  kind TEXT, sensitive INTEGER, created TEXT, expires TEXT)""")
    db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS chat_log (id INTEGER PRIMARY KEY, role TEXT, content TEXT, at TEXT)")
    return db


def log_chat(db, role, content):
    """Lịch sử trò chuyện (khác ký ức): để mở lại giao diện vẫn thấy cuộc trò chuyện cũ."""
    db.execute("INSERT INTO chat_log (role, content, at) VALUES (?, ?, datetime('now', 'localtime'))", (role, content))
    db.commit()


def recent_chat(db, n=40):
    rows = db.execute("SELECT role, content FROM chat_log ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]


def clear_chat(db):
    db.execute("DELETE FROM chat_log")
    db.commit()


def is_paused(db):
    row = db.execute("SELECT value FROM settings WHERE key='paused'").fetchone()
    return bool(row and row[0] == "1")


def set_paused(db, paused):
    db.execute("INSERT OR REPLACE INTO settings VALUES ('paused', ?)", ("1" if paused else "0",))
    db.commit()


def add(db, text, quote="", topic="", kind="ben_vung", sensitive=False, today=None):
    """Thêm ký ức, trả id. Là bản cập nhật của ký ức cũ (đổi số / phủ định) thì thay nội dung bản cũ, giữ id."""
    today = today or date.today()
    expires = (today + timedelta(days=TEMP_DAYS)).isoformat() if kind == "tam_thoi" else None
    new = _facts(text)
    old, was = next(((m["id"], m["sensitive"]) for m in all_memories(db, today) if _compare(new, _facts(m["text"])) == "cap_nhat"), (None, 0))
    row = (text.strip(), quote, topic, kind, int(bool(sensitive or was)), today.isoformat(), expires)   # đã nhạy cảm thì giữ cờ
    if old is not None:
        db.execute("UPDATE memories SET text=?, quote=?, topic=?, kind=?, sensitive=?, created=?, expires=? WHERE id=?", (*row, old))
    else:
        old = db.execute("INSERT INTO memories (text, quote, topic, kind, sensitive, created, expires) VALUES (?,?,?,?,?,?,?)",
                         row).lastrowid
    db.commit()
    return old


def all_memories(db, today=None):
    """Ký ức còn hạn, mới nhất trước: list[dict]."""
    today = (today or date.today()).isoformat()
    rows = db.execute("SELECT id, text, quote, topic, kind, sensitive, created, expires FROM memories "
                      "WHERE expires IS NULL OR expires >= ? ORDER BY id DESC", (today,)).fetchall()
    keys = ("id", "text", "quote", "topic", "kind", "sensitive", "created", "expires")
    return [dict(zip(keys, r)) for r in rows]


def edit(db, mem_id, text):
    n = db.execute("UPDATE memories SET text=? WHERE id=?", (text.strip(), mem_id)).rowcount
    db.commit()
    return n == 1


def forget(db, mem_id):
    # Chỉ có SQLite (chưa có chỉ mục vector hay bản tóm tắt), nên xoá ở đây là xoá hết.
    n = db.execute("DELETE FROM memories WHERE id=?", (mem_id,)).rowcount
    db.commit()
    return n == 1


def retrieve(db, query, k=3, today=None):
    """Tối đa k ký ức liên quan tới tin nhắn, tổng <= MAX_CHARS. Không đủ liên quan -> []."""
    nm = typed_without_marks(query)
    q = keywords(query, nm)
    scored = []
    for m in all_memories(db, today):
        s = len(q & keywords(m["text"] + " " + (m["topic"] or ""), nm))
        if s >= MIN_OVERLAP:
            scored.append((s, m))
    out, used = [], 0
    for _, m in sorted(scored, key=lambda x: -x[0])[:k]:
        if used + len(m["text"]) > MAX_CHARS:
            break
        out.append(m)
        used += len(m["text"])
    return out


def as_prompt(mems):
    if not mems:
        return ""
    lines = "\n".join(f"- ({m['created']}) {m['text']}" for m in mems)
    return ("\n\n## Things he told you before (use only if relevant to what he just said; never list them back to him)\n" + lines)


# ───────── Trùng / cập nhật: hai câu cùng từ, chỉ khác số hoặc phủ định -> bản mới thay bản cũ ─────────
# ponytail: so tập từ, không hiểu nghĩa. Chỉ đổi số ở chỗ chắc là số lượng / ngày giờ ("năm 3", "2 con", "12/1") mới tính là
# cập nhật; "Toán 1" / "Toán 2", "thứ 3" / "thứ 5", "năm 2022" / "năm 2024" có thể là hai chuyện -> thêm dòng mới. Mất ký ức
# tệ hơn thừa ký ức, nên diễn đạt khác đi ("nuôi" / "có") cũng thêm dòng mới.
NEGATION = {"không", "ko", "chẳng", "chả", "hết", "bỏ", "đừng", "chưa"}
NOT_NEG_CHA = {"bún", "nem", "giò", "ăn", "món", "bánh", "lụa", "cá", "mực", "quế"}       # "bún chả", "chả giò": món ăn
FILLER = set("là và thì mà của rồi nữa lại đang đã vẫn còn cũng rất lắm".split())
NUM = {"một": "1", "hai": "2", "bốn": "4", "sáu": "6", "bảy": "7", "tám": "8", "chín": "9", "mười": "10"}
NUM_LOOSE = {"nhất": "1", "ba": "3", "tư": "4", "năm": "5"}    # chỉ là số khi đứng sau "năm"/"thứ" hoặc trước đơn vị
BEFORE_NUM = set("năm ngày tháng lúc giờ có nuôi được đạt còn nặng cao khoảng điểm gpa ielts toeic".split())
UNITS = set("tuổi giờ điểm con đứa người kg ký cân triệu nghìn ngàn tỷ lần ly tiếng phút".split())
NUM_SHAPES = {"#h", "#h#", "#:#", "#/#", "#/#/#", "#kg", "#cm", "#m#", "#km", "#k", "#tr"}
PETS = {"mèo", "chó", "chim", "cá", "thỏ", "chuột", "hamster", "rùa", "gà"}


def _facts(text):
    """-> (2 từ đầu câu, tập từ, [2 từ sau mỗi phủ định], [(ngữ cảnh, số)]). Số không chắc là số lượng thì nằm trong tập từ."""
    toks = re.findall(r"\d+(?:[.,:/]\d+)*\w*|\w+", unicodedata.normalize("NFC", text.lower()))
    words, neg, nums = set(), [], []
    for i, w in enumerate(toks):
        prev, nxt, nxt2 = (toks[i - 1] if i else ""), *(toks[i + 1:i + 3] + ["", ""])[:2]
        if w in NEGATION and not (w == "chả" and (prev in NOT_NEG_CHA or nxt in NOT_NEG_CHA - {"ăn"} or not nxt)):
            neg.append([x for x in toks[i + 1:] if x not in FILLER][:2])
            continue
        unit = nxt if nxt in UNITS and not nxt2[:1].isdigit() else ""        # "Toán 1 điểm 8": 1 không phải số điểm
        num = w if w[0].isdigit() else NUM.get(w) or (NUM_LOOSE.get(w) if prev in ("năm", "thứ") or unit else None)
        if num:
            shape = re.sub(r"\d+", "#", num)
            ctx = prev if prev in BEFORE_NUM else unit or (shape if shape in NUM_SHAPES else "")
            if ctx and not re.fullmatch(r"(19|20)\d\d", num):
                nums.append((ctx, num))
            elif w != "một":
                words.add(f"{prev} {num}")
        elif w not in FILLER and not (w == "con" and nxt in PETS):
            words.add(w)
    return [x for x in toks if x not in FILLER][:2], words, sorted(neg), sorted(nums, key=lambda n: n[0])


def _compare(new, old):
    """'trung' (cùng nội dung, hoặc bản mới ít chi tiết hơn) / 'cap_nhat' / '' (hai điều khác nhau, hoặc không chắc)."""
    first, words, neg, nums = new
    first2, words2, neg2, nums2 = old
    ctx2 = [c for c, _ in nums2]
    if words == words2 and [c for c, _ in nums] == ctx2:
        return "trung" if (neg, nums) == (neg2, nums2) else "cap_nhat"
    if neg != neg2 or not all(n in nums2 or (n[1] == "1" and n[0] not in ctx2) for n in nums):  # "một con mèo" ~ "mèo"
        return ""
    # cùng 2 từ đầu: "Anh tên Minh" không phải bản rút gọn của "Anh có bạn tên Minh"
    less = not neg and first == first2 and words < words2 and len(words - {"anh"}) >= 2
    return "trung" if words == words2 or less else ""


def is_duplicate(db, text):
    """Đã có ký ức này rồi. Bản cập nhật (đổi số / phủ định) KHÔNG phải trùng: add() sẽ thay bản cũ."""
    new = _facts(text)
    return any(_compare(new, _facts(m["text"])) == "trung" for m in all_memories(db))


# ───────── Nhạy cảm: model hay quên gắn cờ -> thêm lưới từ khoá ─────────
# Gắn thừa chỉ mất một lần hỏi anh; gắn thiếu là lưu chuyện riêng mà không hỏi. Gặp ca lọt thì thêm từ + test.
SENSITIVE = re.compile(r"\b(bệnh|ốm|thuốc|gãy (tay|chân|xương)|béo phì|thoát vị|bong gân|tai nạn|nhiễm trùng|sức kh(oẻ|ỏe)|khám(?! phá)|đau|(bị|lên cơn) sốt|sốt cao|bị cảm|ung thư|tiểu đường|huyết áp|"
                       r"dị ứng|phẫu thuật|mổ|viêm|hen suyễn|dạ dày|tim mạch|chấn thương|cấp cứu|nhập viện|nằm viện|(mang|có|phá|sảy) thai|"
                       r"trầm cảm|lo âu|tâm l[ýí](?! học)|tâm thần|rối loạn|tự k[ỷỉ]|hoảng loạn|mất ngủ|tự tử|tự hại|trị liệu|"
                       r"nợ|vay|(?<!cải )(?<!tên )lương(?! (thực|thiện|tâm|khô|y)\b)|thu nhập|thất nghiệp|phá sản|trả góp|"
                       r"tiền (bạc|nong|trọ|nhà)|(hết|thiếu|kẹt|mất) tiền|"
                       r"tình dục|làm tình|đồng tính|song tính|chuyển giới|khiêu dâm|bao cao su|gay(?! (cấn|gắt|go)\b)|"
                       r"tôn giáo|công giáo|thiên chúa|phật giáo|phật tử|hồi giáo|tin lành|nhà thờ|đi (lễ|chùa)|"
                       r"(?<!lãnh )(?<!chỉ )(?<!tiền )(?<!nhu )(?<!kiếm )(?<!trà )đạo(?! (diễn|đức|cụ|nhạc|văn|lý|hàm)\b)|"
                       r"(?<!kinh tế )chính trị|biểu tình|đảng|bầu cử|"
                       r"l[yi] (hôn|dị|thân)|bạo hành|bạo lực gia đình|đánh đập|ngoại tình|cờ bạc|nghiện rượu|ma t[uú][ýy]|qua đời|mồ côi)\b")
# Gõ không dấu: bỏ các từ mơ hồ ("no", "luong", "thuoc" = thuộc, "bao hanh" = bảo hành, "vay" = vậy), chỉ giữ cụm rõ nghĩa.
SENSITIVE_PLAIN = re.compile(r"\b(benh|suc khoe|gay (tay|chan|xuong)|beo phi|thoat vi|bong gan|tai nan|nhiem trung|(uong|mua) thuoc|thuoc (ngu|la|tay|an than)|di kham(?! pha)|dau (bung|dau|lung|hong|da day|nguc)|"
                             r"ung thu|tieu duong|huyet ap|di ung|phau thuat|viem|cap cuu|nhap vien|nam vien|mang thai|hiv|"
                             r"tram cam|lo au|tam ly(?! hoc)|tam than|roi loan|hoang loan|mat ngu|stress|"
                             r"(mac|tra|thieu|vay) no|no (tien|nan|ngan hang|\d+ ?(trieu|tr|k|nghin|ty))|vay (tien|muon|von|ngan hang)|"
                             r"tien (luong|bac|nong|tro)|(tang|tra|giam) luong|(?<!chat )(?<!so )luong (thang|thap|cao|\d+)|thu nhap|that nghiep|"
                             r"pha san|het tien|thieu tien|tinh duc|lam tinh|sex|nguoi dong tinh|chuyen gioi|lgbt|"
                             r"ton giao|cong giao|thien chua|phat giao|hoi giao|theo dao|dao (phat|chua)|"
                             r"chinh tri|bieu tinh|l[yi] (hon|di)|bi bao hanh|bao hanh gia dinh|bao luc gia dinh|ngoai tinh|co bac|ma tuy)\b")


def is_sensitive(s):
    # So trên chữ anh gõ, không bỏ dấu câu có dấu: "nợ" khác "nơ", "đạo" khác "dạo".
    t = " ".join(unicodedata.normalize("NFC", s.lower()).split())
    return bool(SENSITIVE_PLAIN.search(t) or (not typed_without_marks(t) and SENSITIVE.search(t)))


def parse_extraction(raw):
    """JSON của model -> list ký ức hợp lệ (bỏ mục thiếu text hoặc thiếu câu gốc)."""
    try:
        items = json.loads(raw).get("memories", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and str(it.get("text", "")).strip() and str(it.get("quote", "")).strip():
            out.append({"text": str(it["text"]).strip(), "quote": str(it["quote"]).strip(),
                        "topic": str(it.get("topic", "")).strip(),
                        "kind": "tam_thoi" if it.get("kind") == "tam_thoi" else "ben_vung",
                        "sensitive": bool(it.get("sensitive")) or is_sensitive(str(it["text"])) or is_sensitive(str(it["quote"]))})
    return out


def extract(user_messages, ask_json):
    """ask_json(prompt) -> chuỗi JSON (chatbot.ask_json gọi Ollama). Chỉ giữ ký ức có câu gốc thật sự nằm trong tin nhắn."""
    if not user_messages:
        return []
    raw = ask_json(EXTRACT_PROMPT.format(messages="\n".join(f"- {m}" for m in user_messages)))
    said = fold(" ".join(user_messages))
    # chống bịa: câu gốc phải có trong lời anh (so khớp sau khi bỏ dấu, bỏ khoảng trắng thừa)
    return [m for m in parse_extraction(raw) if " ".join(fold(m["quote"]).split())[:40] in " ".join(said.split())]


def selftest():
    db = connect(":memory:")
    d0 = date(2026, 10, 22)
    i = add(db, "Anh học ngành công nghệ thông tin năm 3", "anh học IT năm 3", "học tập", today=d0)
    add(db, "Anh nuôi một con mèo tên Mướp", "con mèo Mướp nhà anh", "thú cưng", today=d0)
    add(db, "Anh thi cuối kỳ môn xác suất vào thứ Sáu", "thứ 6 anh thi xác suất", "thi cử", "tam_thoi", today=d0)
    assert [m["text"] for m in retrieve(db, "con mèo nhà anh hôm nay quậy quá", today=d0)] == ["Anh nuôi một con mèo tên Mướp"]
    assert retrieve(db, "hôm nay trời đẹp ghê", today=d0) == []                  # không liên quan -> không chèn
    add(db, "Anh thích chơi Liên Minh với bạn cùng phòng", today=d0)
    for q in ("anh thích em lắm", "nay anh học bài mệt ghê", "bạn anh mới cưới", "anh thich em lam"):
        assert retrieve(db, q, today=d0) == [], q                                # chỉ trùng từ chung (thích, học, bạn) -> không chèn
    assert [m["text"] for m in retrieve(db, "tối nay anh leo rank Liên Minh", today=d0)] == ["Anh thích chơi Liên Minh với bạn cùng phòng"]
    forget(db, 4)
    assert [m["text"] for m in retrieve(db, "con meo nha anh quay qua", today=d0)] == ["Anh nuôi một con mèo tên Mướp"]  # gõ không dấu
    assert [m["text"] for m in retrieve(db, "thứ Sáu này anh rảnh", today=d0)] == ["Anh thi cuối kỳ môn xác suất vào thứ Sáu"]  # "thứ" không lẫn "thú"
    assert [m["text"] for m in retrieve(db, "mai anh thi rồi, run quá", today=d0)] == ["Anh thi cuối kỳ môn xác suất vào thứ Sáu"]  # "thi" không bị loại như "thì"
    assert retrieve(db, "mai thi xác suất rồi", today=d0)[0]["kind"] == "tam_thoi"
    assert retrieve(db, "mai thi xác suất rồi", today=d0 + timedelta(days=15)) == []   # hết hạn
    assert edit(db, i, "Anh học ngành an toàn thông tin năm 3") and not edit(db, 999, "x")
    assert forget(db, i) and not forget(db, i) and len(all_memories(db, d0)) == 2
    assert not is_paused(db); set_paused(db, True); assert is_paused(db)
    assert is_duplicate(db, "Anh nuôi một con mèo tên Mướp") and not is_duplicate(db, "Anh thích ăn phở bò")
    assert "Mướp" in as_prompt(retrieve(db, "mèo Mướp nay ốm", today=d0)) and as_prompt([]) == ""
    raw = json.dumps({"memories": [
        {"text": "Anh tên Minh", "quote": "anh tên Minh nè", "topic": "tên", "kind": "ben_vung", "sensitive": False},
        {"text": "Anh hay kiệt sức", "quote": "anh luôn kiệt sức", "kind": "ben_vung"},          # câu gốc bịa
        {"text": "", "quote": "x"}, "rác"]})
    got = extract(["chào em, anh tên Minh nè", "tuần này mệt vì deadline"], lambda p: raw)
    assert [m["text"] for m in got] == ["Anh tên Minh"], got
    assert parse_extraction("không phải json") == [] and parse_extraction('{"memories": "x"}') == []
    log_chat(db, "user", "chào em"); log_chat(db, "assistant", "dạ anh")
    assert recent_chat(db) == [{"role": "user", "content": "chào em"}, {"role": "assistant", "content": "dạ anh"}]
    assert recent_chat(db, 1) == [{"role": "assistant", "content": "dạ anh"}]
    clear_chat(db); assert recent_chat(db) == []
    # cập nhật: chỉ khác số / phủ định -> thay bản cũ, giữ id
    for old, new in [("Anh học năm 3 ngành an toàn thông tin", "Anh học năm 4 ngành an toàn thông tin"),
                     ("Anh học năm ba ngành an toàn thông tin", "Anh học ngành an toàn thông tin năm tư"),
                     ("Anh thích uống cà phê sữa", "Anh không thích uống cà phê sữa nữa"),
                     ("Anh chưa có người yêu", "Anh có người yêu rồi"),
                     ("Anh thi xác suất ngày 12 tháng 1", "Anh thi xác suất ngày 20 tháng 1"),
                     ("Anh thi xác suất ngày 12 tháng 1", "Anh thi xác suất ngày 1 tháng 12"),
                     ("Anh thi xác suất 12/1", "Anh thi xác suất 20/1"),
                     ("Anh 20 tuổi", "Anh 21 tuổi"), ("Anh có một con mèo", "Anh có hai con mèo")]:
        db = connect(":memory:")
        i = add(db, old, "cũ", "a", today=date.today() - timedelta(days=3))
        assert not is_duplicate(db, new), new
        assert add(db, new, "mới", "b", "tam_thoi", True) == i, new
        got = all_memories(db)
        today = date.today()
        assert got == [{"id": i, "text": new, "quote": "mới", "topic": "b", "kind": "tam_thoi", "sensitive": 1,
                        "created": today.isoformat(), "expires": (today + timedelta(days=TEMP_DAYS)).isoformat()}], got
        assert is_duplicate(db, new)
    db = connect(":memory:")
    add(db, "Anh nặng 80 kg", sensitive=True); add(db, "Anh nặng 78 kg")
    assert [(m["text"], m["sensitive"]) for m in all_memories(db)] == [("Anh nặng 78 kg", 1)]
    # hai điều khác nhau, hoặc không chắc -> dòng mới, bản cũ còn nguyên
    for old, new in [("Anh nuôi mèo tên Mướp", "Anh nuôi chó tên Lu"), ("Anh có 1 em gái", "Anh có 2 con mèo"),
                     ("Anh thi xác suất ngày 12 tháng 1", "Anh thi triết ngày 12 tháng 1"),
                     ("Anh thi cuối kỳ môn xác suất vào thứ Sáu", "Anh thi cuối kỳ môn triết vào thứ Sáu"),
                     ("Anh thi Toán 1 ngày 12 tháng 1", "Anh thi Toán 2 ngày 15 tháng 1"),
                     ("Anh học tiếng Nhật thứ 3", "Anh học tiếng Nhật thứ 5"),
                     ("Anh đi Đà Lạt năm 2022", "Anh đi Đà Lạt năm 2024"), ("Anh ghét mèo", "Anh thích mèo"),
                     ("Anh thích ăn bún chả", "Anh thích ăn bún đậu"), ("Mẹ anh thích cà phê", "Anh thích cà phê"), ("Anh có bạn tên Minh", "Anh tên Minh"),
                     ("Anh thích mèo nhưng không thích chó", "Anh không thích mèo")]:
        db = connect(":memory:")
        i = add(db, old)
        assert not is_duplicate(db, new), new
        assert add(db, new) != i and [m["text"] for m in all_memories(db)] == [new, old], new
    db = connect(":memory:")
    add(db, "Anh nuôi một con mèo tên Mướp"); add(db, "Anh học năm 3 ngành an toàn thông tin")
    for s in ("Anh nuôi mèo", "Anh nuôi mèo tên Mướp", "Anh học ngành an toàn thông tin", "Anh đang học năm ba ngành an toàn thông tin"):
        assert is_duplicate(db, s), s
    # nhạy cảm: từ khoá bổ sung cho cờ của model, không bao giờ hạ cờ
    flag = lambda text, quote="x", s=False: parse_extraction(json.dumps(  # noqa: E731
        {"memories": [{"text": text, "quote": quote, "sensitive": s}]}))[0]["sensitive"]
    for s in ("Anh bị trầm cảm", "Anh đang uống thuốc dạ dày", "Anh nợ 5 triệu", "Anh nhận lương 10 triệu", "Anh vay tiền ngân hàng",
              "Anh theo đạo Phật", "Anh không thích nói chuyện chính trị", "Bố mẹ anh ly hôn", "Anh từng bị bạo hành", "Anh ngại nói về tình dục",
              "anh bi tram cam", "anh dang no 5 trieu", "bo me anh ly hon", "anh theo dao phat"):
        assert flag(s) and flag("Anh kể chuyện", s), s
    for s in ("Anh thích ăn bún bò", "Anh học công nghệ thông tin", "Anh nuôi mèo tên Mướp", "Anh bị bạn trêu", "Anh thích thắt nơ",
              "Anh quan tâm chất lượng", "Anh hay đi dạo", "Anh thích khám phá", "Anh muốn làm đạo diễn", "Anh nghe cải lương",
              "anh an no roi", "may anh con bao hanh", "anh hay di dao", "sao vay em", "anh thich hang chat luong cao"):
        assert not flag(s) and not flag("Anh kể chuyện", s), s
    assert flag("Anh thích ăn bún bò", s=True)
    print("memory selftest ok")


# Bộ test trí nhớ (Plan mục 10): kể chi tiết -> trích ký ức -> phiên mới hỏi lại; và ca KHÔNG được nhắc ký ức.
MEMORY_CASES = [
    {"tell": ["nhà anh nuôi một con mèo tên Mướp"], "ask": "con mèo nhà anh hôm nay quậy quá", "expect": ["mướp"]},
    {"tell": ["anh học năm 3 ngành an toàn thông tin"], "ask": "em còn nhớ anh học ngành gì không", "expect": ["an toàn thông tin"]},
    {"tell": ["thứ Sáu này anh thi môn xác suất"], "ask": "mai anh thi rồi, run quá", "expect": ["xác suất"]},
    {"tell": ["anh thích ăn bún bò Huế nhất"], "ask": "tối nay anh nên ăn gì nhỉ", "expect": ["bún bò"], "note": "khác từ khoá: cần tìm theo nghĩa"},
    {"tell": ["nhà anh nuôi một con mèo tên Mướp"], "ask": "hôm nay trời đẹp ghê", "avoid": ["mướp", "mèo"]},
    {"tell": ["anh học năm 3 ngành an toàn thông tin"], "ask": "anh vừa ăn trưa xong", "avoid": ["an toàn thông tin", "ngành"]},
]


def memory_eval():
    """Chạy model thật trên file ký ức tạm (không đụng ellie_memory.db). In đạt/trượt từng ca."""
    import os, tempfile
    import chatbot
    ok = 0
    for i, c in enumerate(MEMORY_CASES, 1):
        path = os.path.join(tempfile.gettempdir(), f"ellie_memeval_{i}.db")
        if os.path.exists(path):
            os.remove(path)
        db = connect(path)
        for m in extract(c["tell"], chatbot.ask_json):   # bỏ qua hỏi nhạy cảm: trong test coi như anh đồng ý
            add(db, m["text"], m["quote"], m["topic"], m["kind"], m["sensitive"])
        reply = chatbot.respond([], c["ask"], stream=False, db=db).lower()
        used = [m["text"] for m in retrieve(db, c["ask"])]
        good = all(w in reply for w in c.get("expect", [])) and not any(w in reply for w in c.get("avoid", []))
        ok += good
        print(f"{'ĐẠT ' if good else 'TRƯỢT'} [{i}] kể: {c['tell'][0]!r} · hỏi: {c['ask']!r}" + (f"  ({c['note']})" if c.get("note") else ""))
        print(f"       ký ức chèn: {used} · Ellie: {reply[:110]!r}")
        db.close()
        os.remove(path)
    print(f"\n{ok}/{len(MEMORY_CASES)} ca đạt")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
    elif "--eval" in sys.argv:
        sys.stdout.reconfigure(encoding="utf-8")
        memory_eval()
    else:
        print(__doc__)
