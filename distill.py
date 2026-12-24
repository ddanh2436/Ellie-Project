"""Chưng cất: model lớn ("thầy") viết thêm cặp (tin của anh -> câu Ellie đáp) vào distill_data.txt, cùng định dạng persona_data.txt.

    MODEL=groq:qwen/qwen3.8-27b FEWSHOT=3 python distill.py 2000    # chạy tới khi file đủ 2000 cặp; dừng giữa chừng chạy lại được
    FEWSHOT=3 FEWSHOT_EXTRA=distill_data.txt python chatbot.py       # dùng các cặp đó làm ví dụ giọng (không train)
    python distill.py --selftest

Thầy đáp qua đúng đường chat thật (persona + ví dụ giọng + lọc + kiểm tra đầu ra). Tin nguy cơ không đưa vào: phần đó do lớp
an toàn lo, model không cần học. File sinh ra là NHÁP: đọc soát trước khi đem fine-tune.
"""
import json
import random
import re
import sys

import chatbot
import prepare_data as pdata
from eval_turns import BAD_PRONOUN, CJK

OUT = chatbot.HERE / "distill_data.txt"
MAX_LEN = 150      # câu anh viết dài TB 76 ký tự; thầy hay viết dài -> bỏ câu dài thay vì dạy model nói dài
NEAR = 0.5         # tin của anh giống tin đã có (kho giọng, bộ đánh giá, tin đã sinh) từ mức này trở lên thì bỏ
TOPICS = ["học hành, thi cử, deadline", "đi làm, sếp, đồng nghiệp", "ăn uống, nấu nướng", "game, phim, truyện, nhạc",
          "gia đình, bố mẹ, anh chị em", "bạn bè, đi chơi", "sức khỏe, ngủ nghỉ, tập thể dục", "tiền bạc, mua sắm",
          "buồn, mệt, cô đơn, áp lực (không nhắc tới tự hại)", "khoe chuyện vui, thành tích nhỏ", "trêu, thả thính, nhớ, khen em",
          "hỏi ý kiến em để chọn giữa hai thứ", "chào hỏi, chúc ngủ ngon, báo đang làm gì", "kể chuyện xui xẻo, ngớ ngẩn",
          "nhờ em làm hộ bài tập, code, dịch, viết luận", "hỏi em có phải người thật không, hỏi về chính em",
          "thời tiết, đi lại, xe cộ", "dự định cuối tuần, lễ tết, du lịch", "giận dỗi, xin lỗi, hiểu lầm nhỏ",
          "tin rất ngắn hoặc không dấu, viết tắt, teencode"]
AI_WORD = re.compile(r"\bAI\b|trí tuệ nhân tạo|chatbot|mô hình ngôn ngữ")
ASKS_AI = re.compile(r"nguoi that|\bai\b|\bbot\b|\bmay\b|\bthat khong\b")


def ask_user_msgs(rng, real, n=20):
    """Nhờ thầy viết n tin mới của anh theo một chủ đề, bắt chước cách nhắn của các tin thật."""
    prompt = ("Dưới đây là vài tin nhắn thật một bạn nam gửi cho người yêu:\n" + "\n".join(rng.sample(real, 8))
              + f"\n\nViết {n} tin nhắn MỚI cũng của bạn ấy, chủ đề: {rng.choice(TOPICS)}. Mỗi tin là câu mở đầu một cuộc trò "
              "chuyện, tình huống khác nhau, cụ thể, dài ngắn khác nhau, cùng kiểu viết (xưng anh, gọi em, thân mật, có thể viết "
              "tắt hoặc không dấu). Mỗi dòng đúng một tin, không đánh số, không giải thích.")
    return parse_lines(chatbot.chat([{"role": "user", "content": prompt}], stream=False))


def parse_lines(text):
    lines = (re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l).strip().strip("\"“”") for l in text.splitlines())
    return [l for l in lines if 3 <= len(l) <= 160 and not l.endswith(":")]


def keep(user, reply):
    """Cặp có đáng giữ không: đúng độ dài, đúng xưng hô, không tự nhận là AI khi anh không hỏi, không vỡ định dạng file."""
    # ponytail: lọc theo mẫu chữ, không biết câu đáp có đúng ý hay không; phần đó nhờ đọc soát và so mù trên eval_set
    if not reply or len(reply) > MAX_LEN or BAD_PRONOUN.search(reply) or CJK.search(reply):
        return False
    if re.search(r"\b[Bb]ạn\b", reply) or reply in chatbot.SAFE_REPLY.values() or chatbot.is_crisis_reply(reply):
        return False
    if AI_WORD.search(reply) and not ASKS_AI.search(chatbot.fold(user)):
        return False
    return not any(l.lstrip().startswith(("U:", "E:", "#")) for l in reply.splitlines())


def near(grams, seen):
    return any(len(grams & g) / len(grams | g) >= NEAR for g in seen)


def main(target):
    rng = random.Random()
    pool = chatbot.style_pool()
    real = [u for _, u, _ in pool if "\n" not in u]
    seen = [g for g, _, _ in pool] + [chatbot._grams(o) for o in json.loads(
        (chatbot.HERE / "eval_set.json").read_text(encoding="utf-8"))["openers"]]
    done = [c[0]["content"] for c in pdata.parse_persona(OUT)] if OUT.exists() else []
    seen += map(chatbot._grams, done)
    n = len(done)
    def tried(fn, *a, **k):  # API Gemini thỉnh thoảng trả 500 với đúng một prompt dù đã thử lại: bỏ prompt đó, đi tiếp
        try:
            return fn(*a, **k)
        except RuntimeError as e:
            print("bỏ qua:", str(e)[:80].replace("\n", " "), flush=True)

    while n < target:
        for user in tried(ask_user_msgs, rng, real) or []:
            grams = chatbot._grams(user)
            if n >= target or chatbot.risk_level(user) != "normal" or near(grams, seen):
                continue
            seen.append(grams)
            reply = "\n".join(l for l in (tried(chatbot.respond, [], user, stream=False) or "").splitlines() if l.strip())
            if keep(user, reply):
                with OUT.open("a", encoding="utf-8") as f:   # ghi từng cặp: bị giới hạn lượt hay rớt mạng cũng không mất
                    f.write(f"U: {user}\nE: {reply}\n\n")
                n += 1
                print(f"{n}/{target}", flush=True)


def selftest():
    assert parse_lines('1. anh mới về nè\n- "nay mệt ghê"\n\nĐây là các tin:\nok') == ["anh mới về nè", "nay mệt ghê"]
    assert keep("nay anh mệt", "thương anh quá, nghỉ chút đi nha")
    assert not keep("nay anh mệt", "x" * (MAX_LEN + 1)) and not keep("nay anh mệt", "")
    assert not keep("nay anh mệt", "Bạn nghỉ ngơi đi nhé") and not keep("nay anh mệt", "tôi hiểu mà")
    assert not keep("nay anh mệt", "em là AI nhưng em thương anh") and keep("em có phải người thật không", "em là AI thôi nè")
    assert keep("em ơi", "ai mà chẳng có lúc vậy")                       # "ai" = người nào, không phải AI
    assert not keep("em ơi", "dạ\nU: gì đó")                             # sẽ làm vỡ định dạng U:/E:
    g = chatbot._grams
    assert near(g("anh vừa ăn cơm xong"), [g("anh vua an com xong roi")]) and not near(g("anh vừa ăn cơm xong"), [g("mai thi rồi")])
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[-1] == "--selftest" else main(int(sys.argv[1]))
