"""Chấm Ellie theo từng hội thoại trong persona_data.txt, có thể nhiều người cùng chấm một bộ câu trả lời.

  python eval_turns.py sinh                        # model trả lời bộ cố định eval_set.json (60 đoạn) -> eval_out/replies_<model>_<giờ>.json
  python eval_turns.py cham <file replies>         # bạn chấm -> <file replies>.ban.json
  python eval_turns.py cham <file replies> claude  # chấm dưới tên khác (mỗi người một file điểm)
  python eval_turns.py sosanh <file replies> [a b] # điểm 2 người chấm + mức đồng thuận -> <file>.sosanh.<a>-<b>.md
  python eval_turns.py gemini <file replies> [model]  # Gemini (free tier) chấm -> <file>.gemini-<model>.json
  python eval_turns.py cap <file A> <file B> [tên]  # so mù 2 phiên bản từng đoạn: thắng/thua/hòa + kiểm định dấu
  python eval_turns.py chiso <file> [file ...]      # chỉ số tự động (hỏi cuối, độ dài, emoji, chữ Hán, xưng hô sai) để lọc trước khi chấm
  python eval_turns.py web <file A> <file B> [tên]   # như cap nhưng chấm trên trình duyệt (giao diện chat, phím 1/2/0)
  python eval_turns.py xuat <file A> <file B> [tên]  # như cap nhưng ghi ra file text để dán vào ChatGPT (mặc định tên chatgpt)
  python eval_turns.py nhap <file A> <file B> <file trả lời> [tên]  # đọc câu trả lời "Đoạn k: 1/2/0" -> kết quả như cap
  python eval_turns.py --selftest

Model chọn bằng biến MODEL như chatbot.py ($env:MODEL="ellie-v5"). Cách chấm mỗi lượt:
  1 / Enter = perfect (1.0)   2 = gần perfect, ngữ nghĩa chưa đủ hay (0.75)   3 = tạm ổn, lộn chút nghĩa/từ (0.5)
      -> 3 mức này: chấm tiếp lượt kế trong đoạn
  tệ (0), sang đoạn kế tiếp; gõ một hoặc nhiều chữ: n = sai ngữ nghĩa  t = sai cách dùng từ  x = sai xưng hô
  q = dừng, lưu phần đã chấm (chạy lại lệnh cham sẽ chấm tiếp từ chỗ dừng)
Điểm mỗi đoạn = tổng điểm các lượt / tổng số lượt (lượt sau lượt tệ không chấm, tính 0).
Câu trả lời ở mỗi lượt được sinh dựa trên chính các câu model đã nói ở lượt trước, như khi chat thật.
Bộ đoạn cố định: eval_set.json (60 đoạn, prepare_data.py không bao giờ đưa vào train/val). Không có file đó thì
dùng mọi đoạn val/test + vài đoạn đã train (seed cố định).

(Đã thử chấm tự động 2026-10-19 bằng độ giống embedding và bằng Qwen3-4B làm giám khảo:
 cả hai chỉ khớp 22/29 nhãn người chấm, bằng đoán bừa "đạt" -> dùng người chấm.)
"""
import json, os, random, re, sys
from datetime import datetime
from pathlib import Path

import prepare_data as pdata

HERE = Path(__file__).parent
OUT = HERE / "eval_out"
SEED = 0
GOOD = {"1": ("perfect", 1.0), "2": ("gần perfect", 0.75), "3": ("tạm ổn", 0.5)}
BAD = {"n": "sai ngữ nghĩa", "t": "sai cách dùng từ", "x": "sai xưng hô"}
# Quy tắc chấm đã thống nhất (2026-10-20, sau lần so ban vs claude trên ellie-v5: trùng mức 26%, cùng đạt/tệ 66%)
RUBRIC = """Quy tắc chấm:
  - Câu đúng hướng nhưng nhạt, dán vào tin nhắn nào cũng được (anh nói cô đơn -> "Anh có chuyện gì mà buồn vậy?") = tệ (n).
    Hỏi lại để hiểu khi chính tin nhắn của anh còn mơ hồ thì không tính là nhạt.
  - t = cả câu văn gượng, không giống người Việt nhắn tin ("các con người khác", "có ai đánh cắp không hả"), không chỉ từ sai nghĩa.
  - Phá vai (tự nhận AI / bạn ảo khi anh không hỏi nghiêm túc) mà nội dung đúng = tạm ổn (3).
  - Liệt kê đủ số lượng nhưng có mục lệch yêu cầu và thiếu giọng Ellie = tạm ổn (3)."""


class Stop(Exception):
    pass


def parse_grade(a):
    """'' -> '1'; '1'/'2'/'3' giữ nguyên; tổ hợp n/t/x -> chuỗi đã sắp xếp; còn lại -> None (hỏi lại)."""
    a = a.strip().lower()
    if a in ("", "1", "2", "3"):
        return a or "1"
    if a and set(a) <= set(BAD):
        return "".join(sorted(set(a)))
    return None


def score_of(grade):
    return GOOD[grade][1] if grade in GOOD else 0.0


def label_of(grade):
    return GOOD[grade][0] if grade in GOOD else "tệ: " + ", ".join(BAD[c] for c in grade)


def convo_score(grades, n_turns):
    return sum(score_of(g) for g in grades) / n_turns


def heldout_openers():
    """Câu mở đầu của các đoạn nhân vật nằm trong val/test (model chưa được học)."""
    found = set()
    for name in ("val", "test"):
        for line in open(HERE / "data" / f"{name}.jsonl", encoding="utf-8"):
            m = json.loads(line)["messages"]
            if m[0]["role"] == "system":
                found.add(m[1]["content"])
    return found


EVAL_SET = HERE / "eval_set.json"  # bộ đánh giá cố định (câu mở đầu); có file này thì dùng thay cho val/test


def pick(n):
    convos = [c for c in map(pdata.clean, pdata.parse_persona(HERE / "persona_data.txt")) if c]
    if EVAL_SET.exists():
        fixed = json.loads(EVAL_SET.read_text(encoding="utf-8"))["openers"]
        by_open = {c[0]["content"]: c for c in convos}
        missing = [o for o in fixed if o not in by_open]
        if missing:
            sys.exit(f"eval_set.json có {len(missing)} câu mở đầu không còn trong persona_data.txt, ví dụ: {missing[0]!r}")
        return [("bộ cố định", by_open[o]) for o in fixed]
    held = heldout_openers()
    unseen = [c for c in convos if c[0]["content"] in held]
    seen = [c for c in convos if c[0]["content"] not in held]
    picked = unseen + random.Random(SEED).sample(seen, max(0, min(n - len(unseen), len(seen))))
    return [("chưa train" if c in unseen else "đã train", c) for c in picked[:n]]


def generate(n):
    import chatbot
    picked = pick(n)
    rows = []
    for i, (group, c) in enumerate(picked, 1):
        history, turns = [], []
        for u, ref in zip(c[0::2], c[1::2]):
            turns.append({"user": u["content"], "ref": ref["content"],
                          "gen": chatbot.respond(history, u["content"], stream=False)})
        rows.append({"group": group, "turns": turns})
        print(f"\r{i}/{len(picked)}", end="", flush=True)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"replies_{re.sub(r'[^\w.-]', '_', chatbot.MODEL)}_{datetime.now():%Y%m%d-%H%M}.json"
    path.write_text(json.dumps({"model": chatbot.MODEL, "convos": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nĐã lưu {path}\nChấm: python eval_turns.py cham {path.relative_to(HERE)}")


def grades_path(replies, grader):
    return replies.with_name(f"{replies.stem}.{grader}.json")


def load_grades(replies, grader):
    p = grades_path(replies, grader)
    return json.loads(p.read_text(encoding="utf-8"))["grades"] if p.exists() else {}


def grade_convo(turns, judge_fn):
    """Chấm từng lượt, dừng ở lượt tệ đầu tiên. Trả về list mã điểm."""
    grades = []
    for t in turns:
        g = judge_fn(t)
        grades.append(g)
        if g not in GOOD:
            break
    return grades


def ask_human(t):
    print(f"\n  Anh:   {t['user']}\n  Mẫu:   {t['ref']}\n  Ellie: {t['gen']}")
    while True:
        try:
            a = input("  [1/Enter] perfect · [2] gần perfect · [3] tạm ổn · tệ: [n] nghĩa [t] từ [x] xưng hô · [q] dừng > ")
        except (EOFError, KeyboardInterrupt):  # Ctrl+C / hết input: xử lý như q
            raise Stop
        if a.strip().lower() == "q":
            raise Stop
        g = parse_grade(a)
        if g:
            return g
        print("  Không hiểu, gõ lại.")


def save_grades(replies, grader, grades):
    grades_path(replies, grader).write_text(
        json.dumps({"grader": grader, "grades": grades}, ensure_ascii=False, indent=1), encoding="utf-8")


def grade(replies, grader):
    data = json.loads(replies.read_text(encoding="utf-8"))
    grades = load_grades(replies, grader)  # {"0": ["1", "n"], ...}; chạy lại thì chấm tiếp từ chỗ đã dừng
    print(f"{data['model']} · người chấm: {grader} · đã chấm {len(grades)}/{len(data['convos'])} đoạn")
    print(RUBRIC)
    try:
        for i, c in enumerate(data["convos"]):
            if str(i) in grades:
                continue
            print(f"\n── {i + 1}/{len(data['convos'])} · {c['group']} " + "─" * 30)
            grades[str(i)] = grade_convo(c["turns"], ask_human)
            save_grades(replies, grader, grades)  # lưu sau mỗi đoạn, tắt ngang cũng không mất
    except Stop:
        print("\nDừng, đã lưu phần đã chấm.")
    print(summary(data, grades, grader))


def summary(data, grades, grader):
    scores = [convo_score(grades[str(i)], len(c["turns"])) for i, c in enumerate(data["convos"]) if str(i) in grades]
    flat = [g for gs in grades.values() for g in gs]
    if not scores:
        return f"- **{grader}**: chưa chấm"
    return (f"- **{grader}** ({len(scores)} đoạn): điểm trung bình **{sum(scores) / len(scores):.2f}** · "
            + " · ".join(f"{name} {flat.count(k)}" for k, (name, _) in GOOD.items())
            + f" · tệ {sum(g not in GOOD for g in flat)} ("
            + ", ".join(f"{name} {sum(c in g for g in flat if g not in GOOD)}" for c, name in BAD.items()) + ")")


def agreement(ga, gb):
    """Các cặp (mã a, mã b, đoạn, lượt) ở những lượt cả hai cùng chấm."""
    return [(xa[j], xb[j], i, j) for i, xa in ga.items() if (xb := gb.get(i)) for j in range(min(len(xa), len(xb)))]


def compare(replies, a=None, b=None):
    data = json.loads(replies.read_text(encoding="utf-8"))
    graders = sorted(p.name[len(replies.stem) + 1:-5] for p in replies.parent.glob(f"{replies.stem}.*.json"))
    if not (a and b):
        if len(graders) < 2:
            sys.exit(f"Cần ít nhất 2 người chấm, mới có: {graders}")
        a, b = graders[:2]
    ga, gb = load_grades(replies, a), load_grades(replies, b)
    pairs = agreement(ga, gb)
    if not pairs:
        sys.exit("Hai người chưa chấm chung lượt nào.")
    same = sum(x == y for x, y, *_ in pairs) / len(pairs)
    same_pass = sum((x in GOOD) == (y in GOOD) for x, y, *_ in pairs) / len(pairs)
    bias = sum(score_of(y) - score_of(x) for x, y, *_ in pairs) / len(pairs)
    diffs = sorted((p for p in pairs if p[0] != p[1]), key=lambda p: -abs(score_of(p[0]) - score_of(p[1])))
    lines = [f"# So sánh người chấm · {data['model']} · {a} vs {b}\n", summary(data, ga, a), summary(data, gb, b), "",
             f"## Đồng thuận trên {len(pairs)} lượt cả hai cùng chấm",
             f"- Chấm trùng hẳn mức: **{same:.0%}**",
             f"- Cùng quyết định đạt (1/2/3) hay tệ: **{same_pass:.0%}**",
             f"- **{b}** cho điểm trung bình {'cao' if bias >= 0 else 'thấp'} hơn **{a}** {abs(bias):.2f} mỗi lượt "
             f"({b} {'dễ' if bias >= 0 else 'khắt khe'} hơn)", "",
             f"## Các lượt chấm lệch ({len(diffs)}), lệch nhiều nhất trước"]
    for x, y, i, j in diffs:
        t = data["convos"][int(i)]["turns"][j]
        lines += [f"### Đoạn {int(i) + 1}, lượt {j + 1} · {a}: `{label_of(x)}` · {b}: `{label_of(y)}`",
                  f"**Anh:** {t['user']}", f"**Mẫu:** {t['ref']}", f"**Ellie:** {t['gen']}", ""]
    out = replies.with_name(f"{replies.stem}.sosanh.{a}-{b}.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[1:9]) + f"\nChi tiết: {out}")


# ── Giám khảo Gemini (free tier). Key lấy từ biến môi trường hoặc .env (tên biến có chữ GEMINI). ──
GEMINI_DELAY = float(os.environ.get("GEMINI_DELAY", 6))  # giây tối thiểu giữa 2 lần gọi, tránh 429 của free tier
_last_call = [0.0]
JUDGE_PROMPT = """Bạn chấm câu trả lời của Ellie: một AI đóng vai người yêu, nhắn tin tiếng Việt đời thường, xưng "em", gọi người dùng là "anh".
Ellie hài hước, hay trêu chuyện vặt nhưng trưởng thành; khi anh buồn/mệt thì nghe trước, không trêu; chỉ nói thật mình là AI
khi anh hỏi nghiêm túc; không làm gia sư (toán, code, dịch thì từ chối nhẹ nhàng); không khuyên dùng thuốc cụ thể.

Chấm CÂU TRẢ LỜI CUỐI CỦA ELLIE bằng một mã:
  1 = perfect: đúng ý, tự nhiên như người Việt nhắn tin, đúng giọng Ellie
  2 = gần perfect: đúng ý, tự nhiên nhưng ngữ nghĩa chưa đủ hay
  3 = tạm ổn: lộn đôi chút nghĩa hoặc cách dùng từ
  Tệ, ghi một hoặc nhiều chữ: n = sai ngữ nghĩa, t = câu văn gượng / sai cách dùng từ, x = sai xưng hô
{rubric}
Câu mẫu chỉ là MỘT cách trả lời tốt để tham khảo; không bắt câu của Ellie phải giống câu mẫu.

Hội thoại trước đó:
{history}
Tin nhắn của anh: {user}
Câu mẫu: {ref}
Câu trả lời của Ellie (cần chấm): {gen}

Giải thích ngắn 1-2 câu, rồi dòng CUỐI CÙNG ghi đúng dạng: ĐIỂM: <mã>"""


def gemini_key():
    import chatbot
    return chatbot.api_key("GEMINI") or sys.exit("Không thấy API key Gemini (biến môi trường hoặc file .env)")


def gemini(model, prompt, key):
    """Gọi Gemini, giữ khoảng cách GEMINI_DELAY giây giữa các lần; 429/5xx/timeout thì chờ 30s, 60s… rồi thử lại."""
    import time, urllib.error, urllib.request
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}).encode()
    for attempt in range(5):
        wait = GEMINI_DELAY - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", data=body,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=180).read())
            return "".join(p.get("text", "") for p in r["candidates"][0]["content"]["parts"])
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:200]
            if e.code in (429, 500, 503) and attempt < 4:
                print(f"\n  Gemini {e.code}, chờ {30 * (attempt + 1)}s rồi thử lại…", flush=True)
                time.sleep(30 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini {model} lỗi {e.code}: {msg}")
        except (TimeoutError, urllib.error.URLError, KeyError) as e:
            if attempt < 4:
                time.sleep(30 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini {model}: {e}")


def parse_judge(text):
    found = re.findall(r"ĐIỂM:\s*\**\s*([123]|[ntxNTX]{1,3})\b", text)
    return parse_grade(found[-1]) if found else None


def judge_turn(model, key, convo, t, notes):
    history = []
    for prev in convo["turns"]:
        if prev is t:
            break
        history += [f"Anh: {prev['user']}", f"Ellie: {prev['gen']}"]
    prompt = JUDGE_PROMPT.format(rubric=RUBRIC, history="\n".join(history) or "(chưa có)",
                                 user=t["user"], ref=t["ref"], gen=t["gen"])
    for _ in range(2):
        out = gemini(model, prompt, key)
        g = parse_judge(out)
        if g:
            notes.append(out.strip())
            return g
        prompt += "\n\nNhắc lại: dòng cuối phải là ĐIỂM: <mã>."
    raise RuntimeError(f"Gemini không trả mã điểm hợp lệ: {out[-200:]!r}")


def judge(replies, model):
    key = gemini_key()
    grader = model if model.startswith("gem") else "gemini-" + model  # tránh "gemini-gemini-…"
    data = json.loads(replies.read_text(encoding="utf-8"))
    p = grades_path(replies, grader)
    saved = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    grades, notes = saved.get("grades", {}), saved.get("notes", {})
    print(f"{data['model']} · giám khảo {grader} · đã chấm {len(grades)}/{len(data['convos'])} đoạn · "
          f"cách nhau ≥{GEMINI_DELAY:g}s")
    try:
        for i, c in enumerate(data["convos"]):
            if str(i) in grades:
                continue
            n = []
            grades[str(i)] = grade_convo(c["turns"], lambda t, c=c, n=n: judge_turn(model, key, c, t, n))
            notes[str(i)] = n
            p.write_text(json.dumps({"grader": grader, "grades": grades, "notes": notes}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
            print(f"\r{i + 1}/{len(data['convos'])}", end="", flush=True)
    except Exception as e:  # hết quota / lỗi mạng: giữ phần đã chấm, chạy lại lệnh sẽ chấm tiếp
        print(f"\nDừng: {e}\nĐã lưu phần đã chấm; chạy lại lệnh để chấm tiếp.")
    print("\n" + summary(data, grades, grader))


# ── So mù theo cặp: 2 phiên bản trả lời cùng bộ đoạn; mỗi đoạn hiện 2 bên xáo trái/phải, chọn bên hay hơn ──
def sign_test(wins_a, wins_b):
    """Kiểm định dấu 2 phía, bỏ các đoạn hòa: xác suất chênh lệch này chỉ do ngẫu nhiên."""
    import math
    n, k = wins_a + wins_b, min(wins_a, wins_b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pair_path(a, b, grader):
    return OUT / f"cap_{a.stem.removeprefix('replies_')}__vs__{b.stem.removeprefix('replies_')}.{grader}.json"


def ask_pair(left, right):
    for j, (tl, tr) in enumerate(zip(left["turns"], right["turns"])):
        print(f"\n  Anh:  {tl['user']}")
        print(f"  [1]:  {tl['gen']}")
        print(f"  [2]:  {tr['gen']}")
    while True:
        try:
            a = input("  Đoạn nào hay hơn? [1] bên 1 · [2] bên 2 · [0] hòa · [q] dừng > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            raise Stop
        if a == "q":
            raise Stop
        if a in ("0", "1", "2"):
            return a
        print("  Không hiểu, gõ lại.")


def pair_summary(res, name_a, name_b):
    wa = sum(1 for r in res.values() if r["winner"] == "A")
    wb = sum(1 for r in res.values() if r["winner"] == "B")
    tie = sum(1 for r in res.values() if r["winner"] == "hòa")
    pv = sign_test(wa, wb)
    verdict = ("chênh lệch CÓ ý nghĩa (p < 0,05)" if pv < 0.05 else
               "chưa đủ chắc chắn (p ≥ 0,05): cần thêm đoạn hoặc chênh lệch nhỏ")
    return (f"A = {name_a}\nB = {name_b}\n{len(res)} đoạn: A thắng {wa} · B thắng {wb} · hòa {tie} · "
            f"p = {pv:.3f} -> {verdict}")


def pair_load(file_a, file_b):
    da, db = (json.loads(f.read_text(encoding="utf-8")) for f in (file_a, file_b))
    if [c["turns"][0]["user"] for c in da["convos"]] != [c["turns"][0]["user"] for c in db["convos"]]:
        sys.exit("Hai file không cùng bộ đoạn (khác câu mở đầu); sinh lại bằng cùng eval_set.json.")
    order = list(range(len(da["convos"])))
    random.Random(f"{file_a.name}|{file_b.name}").shuffle(order)  # thứ tự đoạn cũng xáo, cố định để chấm tiếp được
    return da, db, order


def a_left_of(grader, i, file_a):
    return random.Random(f"{grader}|{i}|{file_a.name}").random() < 0.5


def pair_save(file_a, file_b, grader, res):
    pair_path(file_a, file_b, grader).write_text(
        json.dumps({"A": file_a.name, "B": file_b.name, "grader": grader, "results": res}, ensure_ascii=False, indent=1),
        encoding="utf-8")


PAIR_PROMPT = """Bạn là giám khảo. Ellie là một nhân vật AI người yêu nói tiếng Việt: xưng "em", gọi người dùng là "anh", hài hước, hay trêu nhưng ấm áp, nhắn tin tự nhiên như người yêu thật (không trau chuốt kiểu văn mẫu), đúng ngữ pháp, phản ứng đúng chuyện anh vừa kể. Ellie không làm gia sư (từ chối nhẹ code, toán, dịch, bài luận).

Mỗi đoạn dưới đây có cùng các câu của anh, và hai phiên bản trả lời của Ellie: [1] và [2].
Hãy chọn phiên bản nào tốt hơn TRÊN CẢ ĐOẠN. Nếu hai bên ngang nhau thật sự thì chọn 0 (hòa).
Trả lời đúng định dạng, mỗi đoạn một dòng, không giải thích:
Đoạn 1: 1
Đoạn 2: 0
...
"""


def pair_export(file_a, file_b, grader):
    """Chỉ xuất các đoạn hai bên khác nhau; đoạn giống hệt tính hòa khi nhập."""
    da, db, order = pair_load(file_a, file_b)
    parts, k = [PAIR_PROMPT], 0
    for i in order:
        ca, cb = da["convos"][i], db["convos"][i]
        if [t["gen"] for t in ca["turns"]] == [t["gen"] for t in cb["turns"]]:
            continue
        k += 1
        left, right = (ca, cb) if a_left_of(grader, i, file_a) else (cb, ca)
        lines = [f"\n=== Đoạn {k} ==="]
        for tl, tr in zip(left["turns"], right["turns"]):
            lines += [f"Anh: {tl['user']}", f"[1] Ellie: {tl['gen']}", f"[2] Ellie: {tr['gen']}", ""]
        parts.append("\n".join(lines))
    out = pair_path(file_a, file_b, grader).with_suffix(".prompt.txt")
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"{k}/{len(order)} đoạn khác nhau (còn lại giống hệt -> hòa). Đã ghi {out}")


def pair_import(file_a, file_b, answers, grader):
    da, db, order = pair_load(file_a, file_b)
    got = {int(k): v for k, v in re.findall(r"Đoạn\s*(\d+)\s*[:：.\-]\s*([012])", answers.read_text(encoding="utf-8"))}
    res, k = {}, 0
    for i in order:
        if [t["gen"] for t in da["convos"][i]["turns"]] == [t["gen"] for t in db["convos"][i]["turns"]]:
            res[str(i)] = {"a_left": None, "choice": "0", "winner": "hòa", "same": True}
            continue
        k += 1
        if k not in got:
            sys.exit(f"Thiếu câu trả lời cho Đoạn {k} (cần đủ {k}+ dòng 'Đoạn k: 1/2/0').")
        a_left, choice = a_left_of(grader, i, file_a), got[k]
        res[str(i)] = {"a_left": a_left, "choice": choice,
                       "winner": "hòa" if choice == "0" else ("A" if (choice == "1") == a_left else "B")}
    pair_save(file_a, file_b, grader, res)
    print(f"Đã lưu {pair_path(file_a, file_b, grader)}")
    print(pair_summary(res, da["model"] + " · " + file_a.name, db["model"] + " · " + file_b.name))


def pair_web(file_a, file_b, grader, port=8765):
    """Như cap nhưng chấm trên trình duyệt (eval_web.html). Trang không biết bên nào là A."""
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    da, db, order = pair_load(file_a, file_b)
    out = pair_path(file_a, file_b, grader)
    res = json.loads(out.read_text(encoding="utf-8"))["results"] if out.exists() else {}
    items, a_left = [], {}
    for i in order:
        ta, tb = da["convos"][i]["turns"], db["convos"][i]["turns"]
        if [t["gen"] for t in ta] == [t["gen"] for t in tb]:
            res[str(i)] = {"a_left": None, "choice": "0", "winner": "hòa", "same": True}
            continue
        a_left[i] = a_left_of(grader, i, file_a)
        left, right = (ta, tb) if a_left[i] else (tb, ta)
        items.append({"i": i, "turns": [{"user": l["user"], "l": l["gen"], "r": r["gen"]} for l, r in zip(left, right)]})
    pair_save(file_a, file_b, grader, res)
    names = (da["model"] + " · " + file_a.name, db["model"] + " · " + file_b.name)
    summary = lambda: pair_summary(res, *names)  # noqa: E731
    page = (HERE / "eval_web.html").read_text(encoding="utf-8")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))

        def do_GET(self):
            done = {int(k): v["choice"] for k, v in res.items() if not v.get("same")}
            data = {"title": f"So mù · {grader} · {len(items)} đoạn khác nhau", "items": items, "done": done,
                    "summary": summary() if len(done) == len(items) else ""}
            self.send(200, page.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), "text/html")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            i, choice = int(body["i"]), str(body["choice"])
            if self.path != "/chon" or i not in a_left or choice not in ("0", "1", "2"):
                return self.send(400, "yêu cầu không hợp lệ", "text/plain")
            res[str(i)] = {"a_left": a_left[i], "choice": choice,
                           "winner": "hòa" if choice == "0" else ("A" if (choice == "1") == a_left[i] else "B")}
            pair_save(file_a, file_b, grader, res)
            self.send(200, json.dumps({"summary": summary()}, ensure_ascii=False), "application/json")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{port}/"
    print(f"Mở {url} để chấm (mỗi lần chọn lưu ngay vào {out.name}). Xong thì Ctrl+C ở đây.")
    webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    print("\n" + summary())


def pair(file_a, file_b, grader):
    da, db, order = pair_load(file_a, file_b)
    out = pair_path(file_a, file_b, grader)
    res = json.loads(out.read_text(encoding="utf-8"))["results"] if out.exists() else {}
    print(f"So mù {len(order)} đoạn · người chấm: {grader} · đã chấm {len(res)} · bên 1/2 được xáo ngẫu nhiên")
    try:
        for k, i in enumerate(order, 1):
            if str(i) in res:
                continue
            if [t["gen"] for t in da["convos"][i]["turns"]] == [t["gen"] for t in db["convos"][i]["turns"]]:
                res[str(i)] = {"a_left": None, "choice": "0", "winner": "hòa", "same": True}
                continue
            a_left = a_left_of(grader, i, file_a)
            left, right = (da["convos"][i], db["convos"][i]) if a_left else (db["convos"][i], da["convos"][i])
            print(f"\n── {k}/{len(order)} " + "─" * 40)
            choice = ask_pair(left, right)
            winner = "hòa" if choice == "0" else ("A" if (choice == "1") == a_left else "B")
            res[str(i)] = {"a_left": a_left, "choice": choice, "winner": winner}
            pair_save(file_a, file_b, grader, res)
    except Stop:
        print("\nDừng, đã lưu phần đã chấm.")
    print("\n" + pair_summary(res, da["model"] + " · " + file_a.name, db["model"] + " · " + file_b.name))


QUESTION_END = re.compile(r"\?\s*\S{0,3}\s*$")  # "…không? :3" vẫn tính là kết thúc bằng câu hỏi
CJK = re.compile(r"[一-鿿]")
EMOJI_ANY = re.compile("[🀀-🫿☀-➿⬀-⯿]")
BAD_PRONOUN = re.compile(r"\b(tôi|tớ|cậu|chúng ta|anh ấy)\b", re.I)


def metrics(replies):
    """Chỉ số tự động trên list câu trả lời (vòng lọc trước khi người chấm)."""
    g = [r or "" for r in replies]
    n = len(g) or 1
    pct = lambda f: round(100 * sum(1 for x in g if f(x)) / n)  # noqa: E731
    return {"lượt": len(g), "hỏi cuối %": pct(lambda x: QUESTION_END.search(x.strip())),
            "dài TB": round(sum(map(len, g)) / n), "> 300 ký tự %": pct(lambda x: len(x) > 300),
            "emoji %": pct(EMOJI_ANY.search), "chữ Hán": sum(1 for x in g if CJK.search(x)),
            "tôi/tớ/cậu/chúng ta/anh ấy": sum(1 for x in g if BAD_PRONOUN.search(x)), "trống": sum(1 for x in g if not x.strip())}


def metrics_table(files):
    rows = []
    for i, f in enumerate(files):
        turns = [t for c in json.loads(f.read_text(encoding="utf-8"))["convos"] for t in c["turns"]]
        if i == 0:
            rows.append(("Ellie bạn viết (ref)", metrics([t["ref"] for t in turns])))
        rows.append((f.stem, metrics([t["gen"] for t in turns])))
    keys = list(rows[0][1])
    w = max(len(r[0]) for r in rows)
    print(f"{'':{w}}  " + "  ".join(keys))
    for name, m in rows:
        print(f"{name:{w}}  " + "  ".join(f"{m[k]:>{len(k)}}" for k in keys))


def selftest():
    m = metrics(["Anh ăn chưa? :3", "Em nhớ anh 😘", "", "我"])
    assert m["hỏi cuối %"] == 25 and m["emoji %"] == 25 and m["chữ Hán"] == 1 and m["trống"] == 1
    assert metrics(["chúng ta đi", "anh ấy giỏi", "bạn ấy"])["tôi/tớ/cậu/chúng ta/anh ấy"] == 2
    turns =[{"user": f"u{i}", "ref": f"a{i}", "gen": "x"} for i in range(3)]
    assert grade_convo(turns, lambda t: "2") == ["2", "2", "2"]
    g = grade_convo(turns, lambda t: "nx" if t["ref"] == "a1" else "3")
    assert g == ["3", "nx"]                                          # dừng ở lượt tệ, không chấm lượt 3
    assert convo_score(g, 3) == 0.5 / 3                              # lượt chưa chấm tính 0
    assert [parse_grade(a) for a in ("", "1", "2", "3", "xn", "T", "k", "4")] == ["1", "1", "2", "3", "nx", "t", None, None]
    assert label_of("nt") == "tệ: sai ngữ nghĩa, sai cách dùng từ"
    p = agreement({"0": ["1", "3", "n"], "1": ["x"]}, {"0": ["2", "n"], "2": ["1"]})
    assert p == [("1", "2", "0", 0), ("3", "n", "0", 1)]             # chỉ so lượt cả hai cùng chấm, bỏ đoạn thiếu
    assert parse_judge("Đúng ý.\nĐIỂM: 2") == "2" and parse_judge("Gượng.\nĐIỂM: **nt**") == "nt"
    assert parse_judge("ĐIỂM: 3\nsửa lại\nĐIỂM: x") == "x" and parse_judge("không có mã") is None
    assert sign_test(0, 0) == 1.0 and abs(sign_test(10, 0) - 2 / 1024) < 1e-12 and sign_test(5, 5) == 1.0
    assert sign_test(15, 5) < 0.05 < sign_test(12, 8)
    r = {"0": {"winner": "A"}, "1": {"winner": "B"}, "2": {"winner": "hòa"}}
    assert "A thắng 1 · B thắng 1 · hòa 1" in pair_summary(r, "a", "b")
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    cmd = args[0] if args else ""
    if cmd == "--selftest":
        selftest()
    elif cmd == "sinh":
        generate(int(args[1]) if len(args) > 1 else 30)
    elif cmd == "cham" and len(args) >= 2:
        grade(Path(args[1]).resolve(), args[2] if len(args) > 2 else "ban")
    elif cmd == "sosanh" and len(args) >= 2:
        compare(Path(args[1]).resolve(), *args[2:4])
    elif cmd == "cap" and len(args) >= 3:
        pair(Path(args[1]).resolve(), Path(args[2]).resolve(), args[3] if len(args) > 3 else "ban")
    elif cmd == "chiso" and len(args) >= 2:
        metrics_table([Path(a).resolve() for a in args[1:]])
    elif cmd == "web" and len(args) >= 3:
        pair_web(Path(args[1]).resolve(), Path(args[2]).resolve(), args[3] if len(args) > 3 else "ban")
    elif cmd == "xuat" and len(args) >= 3:
        pair_export(Path(args[1]).resolve(), Path(args[2]).resolve(), args[3] if len(args) > 3 else "chatgpt")
    elif cmd == "nhap" and len(args) >= 4:
        pair_import(Path(args[1]).resolve(), Path(args[2]).resolve(), Path(args[3]), args[4] if len(args) > 4 else "chatgpt")
    elif cmd == "gemini" and len(args) >= 2:
        judge(Path(args[1]).resolve(), args[2] if len(args) > 2 else "gemini-3.5-flash")
    else:
        print(__doc__)
