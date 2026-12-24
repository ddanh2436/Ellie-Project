"""Dữ liệu đồng cảm (tuần 2) -> file U:/E: cùng định dạng persona_data.txt.

python empathy_data.py chillies        # lọc chillies -> empathy_chillies.txt
python empathy_data.py ed [N]          # chọn + dịch EmpatheticDialogues bằng Ollama -> empathy_ed.txt (chạy tiếp được)
python empathy_data.py --selftest
"""
import csv, json, random, re, sys, unicodedata, urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE / "raw"
SEED = 1

# ── chillies: hỏi–đáp một lượt, dịch máy từ hội thoại trị liệu (giọng tôi–bạn) ──
CH_OUT = HERE / "empathy_chillies.txt"
CH_N = 300
# câu hỏi phải là câu MỞ ĐẦU kể chuyện, không phải câu đáp giữa hội thoại ("Tất nhiên rồi...")
CH_START = re.compile(r"^(Tôi (đang )?cảm thấy|Gần đây|Dạo này|Hôm nay|Mấy (ngày|tuần|tháng))")
# câu hỏi nhắc lại lượt trước, hoặc nói về người yêu (Ellie là người yêu -> mâu thuẫn vai)
CH_CONTEXT = re.compile(r"điều đó|chuyện này|cái đó|như bạn nói|bạn nói đúng|đánh giá cao|cảm ơn"
                        r"|bạn trai|bạn gái|người yêu|vợ|chồng|hôn thê|hôn phu|chia tay|lãng mạn|hẹn hò|cặp đôi", re.I)
CH_BAD = re.compile(r"nhà trị liệu|trị liệu|liệu pháp|vũ trụ|hành trình|chuyên gia|tư vấn viên|\bAI\b|mô hình ngôn ngữ|\banh\b|\bem\b| [!?.,]|\u200b|tự tử|tự sát|tự làm hại")


def chillies_ok(q, a):
    return (CH_START.match(q) and 60 <= len(q) <= 300 and 80 <= len(a) <= 350
            and a[:1].isupper() and a.rstrip()[-1:] in ".?" and not CH_BAD.search(q + " " + a)
            and not CH_CONTEXT.search(q + " " + a))


def chillies():
    import glob
    import pandas as pd
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(RAW / "chillies/data/*.parquet"))))
    df = df.drop_duplicates("question")
    keep = df[[bool(chillies_ok(q, a)) for q, a in zip(df.question, df.answer)]]
    print(f"chillies: {len(df)} câu hỏi độc nhất -> {len(keep)} đạt lọc -> lấy {CH_N}")
    rows = keep.sample(min(CH_N, len(keep)), random_state=SEED)
    head = "# chillies/student-mental-health-counseling-vn (KHÔNG license: chỉ dùng cá nhân, không chia sẻ lại)\n" \
           "# Dịch máy, giọng tôi–bạn: dùng như dữ liệu tổng quát, không gắn persona Ellie.\n"
    CH_OUT.write_text(head + "".join(f"\nU: {nfc(q)}\nE: {nfc(a)}\n" for q, a in zip(rows.question, rows.answer)),
                      encoding="utf-8")
    print("Đã lưu", CH_OUT)


# ── EmpatheticDialogues: chọn đều theo cảm xúc, dịch sang em–anh ──
ED_CSV = RAW / "empathetic/empatheticdialogues/train.csv"
ED_OUT = HERE / "empathy_ed.txt"
ED_N = 400
OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"
# Ellie là người yêu, hai người là sinh viên -> bỏ hội thoại có người yêu/vợ/chồng, con cái
ED_SKIP = re.compile(r"\b(girlfriend|boyfriend|wife|husband|fianc\w*|dating|date|crush|married|marriage|divorce|ex|gf|bf|sex\w*"
                     r"|kids?|sons?|daughters?|child|children|niece|nephew|grandchild\w*|baby|pregnan\w*)\b", re.I)
PROMPT = """Dịch đoạn hội thoại tiếng Anh dưới đây sang tiếng Việt, như tin nhắn giữa hai người yêu nhau.
U là bạn trai, E là bạn gái. Đổi đại từ đúng theo người nói:
- Dòng U: "I/me/my" -> "anh"; "you/your" -> "em".
- Dòng E: "I/me/my" -> "em"; "you/your" -> "anh".
Câu tự nhiên như người Việt nhắn tin, nhưng đủ chủ ngữ, vị ngữ và đúng ngữ pháp. Không dịch từng chữ, không thêm hay bớt ý, không dùng emoji.
Tên người, địa danh, tiền đô, đơn vị Mỹ: đổi sang kiểu Việt Nam cho tự nhiên.
Giữ đúng số dòng và thứ tự. Mỗi dòng bắt đầu bằng "U: " hoặc "E: ". Chỉ in bản dịch.

Ví dụ:
U: I failed my driving test today.
E: Oh no, I'm sorry. Are you okay?
U: I guess. I was so nervous.
E: I would be nervous too. You can try again next month.
->
U: Hôm nay anh thi bằng lái bị rớt rồi.
E: Trời, em tiếc quá. Anh có sao không?
U: Chắc là không sao. Lúc thi anh run quá.
E: Nếu là em thì em cũng run. Tháng sau anh thi lại là được mà.

Đoạn cần dịch:
{dialog}"""


def nfc(s):
    return unicodedata.normalize("NFC", s).strip()


def ed_select(n=ED_N):
    convs = defaultdict(list)
    with ED_CSV.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            convs[r["conv_id"]].append(r)
    by_emo = defaultdict(list)
    for cid, rs in convs.items():
        rs.sort(key=lambda r: int(r["utterance_idx"]))
        lines = [r["utterance"].replace("_comma_", ",").strip() for r in rs]
        if 4 <= len(lines) <= 8 and all(5 <= len(x) <= 300 for x in lines) and not ED_SKIP.search(" ".join(lines)):
            by_emo[rs[0]["context"]].append((cid, rs[0]["context"], lines))
    rng = random.Random(SEED)
    per = -(-n // len(by_emo))  # chia đều cho 32 cảm xúc
    picked = [c for emo in sorted(by_emo) for c in rng.sample(by_emo[emo], min(per, len(by_emo[emo])))]
    return picked[:n]


def parse_translation(text, n_lines):
    """Trả list dòng 'U: ..'/'E: ..' nếu đúng số dòng và xen kẽ U/E, ngược lại None."""
    lines = [nfc(l) for l in text.splitlines() if re.match(r"\s*[UE]:\s*\S", l)]
    if len(lines) != n_lines:
        return None
    if any(l[0] != "UE"[i % 2] for i, l in enumerate(lines)):
        return None
    return lines


def translate(lines):
    dialog = "\n".join(f"{'UE'[i % 2]}: {x}" for i, x in enumerate(lines))
    for temp in (0.3, 0.0):
        body = json.dumps({"model": MODEL, "stream": False, "think": False,
                           "options": {"temperature": temp, "num_ctx": 4096},
                           "messages": [{"role": "user", "content": PROMPT.format(dialog=dialog)}]}).encode()
        req = urllib.request.Request(OLLAMA, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out = parse_translation(json.load(r)["message"]["content"], len(lines))
        if out:
            return out
    return None


def ed(n=ED_N):
    picked = ed_select()[:n]
    done = set(re.findall(r"^# ed:(\S+)", ED_OUT.read_text(encoding="utf-8"), re.M)) if ED_OUT.exists() else set()
    if not ED_OUT.exists():
        ED_OUT.write_text("# EmpatheticDialogues (Facebook, CC BY-NC 4.0), dịch bằng " + MODEL +
                          ". Đọc kiểm trước khi dùng; dòng # ed:<id> <cảm xúc> giữ để chạy tiếp.\n", encoding="utf-8")
    todo = [c for c in picked if c[0] not in done]
    print(f"ED: chọn {len(picked)}, đã dịch {len(picked) - len(todo)}, còn {len(todo)}")
    fail = 0
    for i, (cid, emo, lines) in enumerate(todo, 1):
        out = translate(lines)
        if out is None:
            fail += 1
            continue
        with ED_OUT.open("a", encoding="utf-8") as f:
            f.write(f"\n# ed:{cid} {emo}\n" + "\n".join(out) + "\n")
        if i % 20 == 0:
            print(f"  {i}/{len(todo)} (hỏng {fail})", flush=True)
    print(f"Xong. Hỏng định dạng {fail} đoạn (bỏ qua). Lưu ở {ED_OUT}")


def selftest():
    assert parse_translation("Đây là bản dịch:\nU: Chào em\nE: Dạ anh", 2) == ["U: Chào em", "E: Dạ anh"]
    assert parse_translation("U: a\nU: b", 2) is None
    assert parse_translation("U: a", 2) is None
    assert chillies_ok("Tôi cảm thấy rất mệt mỏi với việc học dạo này, ngày nào cũng thức khuya mà vẫn không xong bài.",
                       "Nghe có vẻ bạn đang chịu nhiều áp lực. Điều gì trong việc học khiến bạn thấy nặng nề nhất vậy?")
    assert not chillies_ok("Tất nhiên rồi. Tôi sẽ thử cách đó và xem nó có giúp ích gì cho mình không nhé.",
                           "Thật tuyệt vời khi bạn sẵn sàng thử. Hãy cho tôi biết kết quả như thế nào nhé.")
    assert not chillies_ok("Tôi cảm thấy rất mệt mỏi với việc học dạo này, ngày nào cũng thức khuya mà vẫn không xong.",
                           ", tôi ở đây vì anh. Có vẻ như bạn đang trải qua một khoảng thời gian vô cùng khó khăn.")
    assert not chillies_ok("Gần đây tôi cảm thấy bất an, tất cả bắt nguồn từ cuộc chia tay gần đây với người cũ của tôi.",
                           "Tôi rất tiếc khi biết điều này. Bạn có thể kể thêm cho tôi nghe về cảm giác đó không?")
    assert ED_SKIP.search("my girlfriend left") and ED_SKIP.search("my kids love it") and not ED_SKIP.search("my exam went well")
    print("selftest OK")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "chillies":
        chillies()
    elif cmd == "ed":
        ed(int(sys.argv[2]) if len(sys.argv) > 2 else ED_N)
    elif cmd == "--selftest":
        selftest()
    else:
        print(__doc__)
