"""Tuần 2: gom dữ liệu về format `messages`, làm sạch, loại trùng, chia train/val/test.

python prepare_data.py             # ghi data/{train,val,test}.jsonl
python prepare_data.py --selftest
"""
import json, random, re, sys, unicodedata
from pathlib import Path
from datetime import datetime
from statistics import median

HERE = Path(__file__).parent
OUT = HERE / "data"
SEED = 42
PERSONA_REPEAT = 2      # lặp dữ liệu nhân vật trong train, plan: không quá 2
# Dữ liệu tổng quát chỉ để giữ khả năng nói chung, không được lấn giọng Ellie. Chạy thử 2026-10-15 với
# 1.200 hội thoại nguyên vẹn: nhân vật chỉ chiếm 0,9% chữ được học -> model nói giọng trợ lý dịch máy.
GENERAL_TURNS = 2       # giữ 2 cặp hỏi–đáp đầu của mỗi hội thoại tổng quát
GENERAL_MAX_ANSWER = 500  # bỏ hội thoại có câu trả lời dài hơn (ký tự)
GENERAL_RATIO = 1.0     # chữ trả lời tổng quát ≈ RATIO × chữ trả lời nhân vật (sau khi lặp)
MAX_CHARS = 5000        # ponytail: xấp xỉ 2048 token (~2,5–3 ký tự/token tiếng Việt); đo bằng tokenizer thật trên Kaggle
SPLIT = (0.85, 0.10, 0.05)

BAD_PHRASES = ["mô hình ngôn ngữ", "người mẫu ngôn ngữ",  # bản dịch máy sai của "language model"
               "mô hình ai", "là một ai", "là một trợ lý ai", "tôi không có cảm xúc",
               "openai", "chatgpt", "as an ai"]


def nfc(s):
    return unicodedata.normalize("NFC", s).strip()


def fold(s):
    t = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return re.sub(r"\W+", " ", "".join(c for c in t if unicodedata.category(c) != "Mn")).strip()


def parse_persona(path):
    """persona_data.txt -> list[list[{role, content}]]"""
    convos = []
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        msgs = []
        for line in block.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            m = re.match(r"([UE]):\s*(.*)", line)
            if m:
                msgs.append({"role": "user" if m[1] == "U" else "assistant", "content": m[2]})
            elif msgs:
                msgs[-1]["content"] += "\n" + line
        if msgs:
            convos.append(msgs)
    return convos


def load_5cd():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca", "vi_chatalpaca_cleaned.json",
                        repo_type="dataset")
    roles = {"human": "user", "gpt": "assistant"}
    return [[{"role": roles[t["from"]], "content": t["value"]} for t in x["conversations"]]
            for x in json.loads(Path(p).read_text(encoding="utf-8"))]


def clean(convo):
    """Chuẩn hóa NFC; trả None nếu mẫu hỏng."""
    msgs = []
    for m in convo:  # nhiều tin liên tiếp của cùng một người (nhắn từng dòng) -> gộp thành một lượt
        if msgs and msgs[-1]["role"] == m["role"]:
            msgs[-1]["content"] += "\n" + nfc(m["content"])
        else:
            msgs.append({"role": m["role"], "content": nfc(m["content"])})
    while msgs and msgs[-1]["role"] == "user":  # lượt user cuối không có câu đáp để học, cắt bỏ
        msgs.pop()
    roles = [m["role"] for m in msgs]
    if not msgs or roles[0] != "user" or roles[-1] != "assistant":
        return None
    if any(a == b for a, b in zip(roles, roles[1:])) or any(not m["content"] for m in msgs):
        return None
    if sum(len(m["content"]) for m in msgs) > MAX_CHARS:
        return None
    if any(p in m["content"].lower() for m in msgs if m["role"] == "assistant" for p in BAD_PHRASES):
        return None
    return msgs


def dedupe(convos):
    # ponytail: gần trùng = trùng 150 ký tự đầu của câu hỏi đầu VÀ câu đáp đầu, sau khi bỏ dấu/dấu câu.
    # (Chỉ so câu hỏi thì 2 đoạn "em ơi" khác cách đáp bị coi là trùng.) Bỏ sót paraphrase;
    # dùng MinHash (datasketch) nếu sau này trộn nhiều nguồn/bản dịch.
    seen, out = set(), []
    for c in convos:
        key = (fold(c[0]["content"])[:150], fold(c[1]["content"])[:150])
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


NEAR_DUP = 0.8  # Jaccard của cụm 4 ký tự trên cả hội thoại; >= ngưỡng coi là gần trùng


def shingles(convo, k=4):
    t = " ".join(fold(m["content"]) for m in convo)
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


def near_dedupe(convos, keep_first=()):
    """Bỏ hội thoại gần trùng (chỉ khác vài chữ). Đoạn có câu mở đầu trong keep_first (bộ đánh giá) được xét trước
    và luôn giữ, nên đoạn train gần trùng với đề đánh giá bị bỏ (chống lọt đề).
    ponytail: so từng cặp O(n^2), ổn với vài trăm hội thoại nhân vật; MinHash/LSH nếu lên hàng chục nghìn."""
    ordered = [c for c in convos if c[0]["content"] in keep_first] + [c for c in convos if c[0]["content"] not in keep_first]
    kept, sigs, dropped = [], [], []
    for c in ordered:
        sh = shingles(c)
        if c[0]["content"] not in keep_first and any(len(sh & o) / len(sh | o) >= NEAR_DUP for o in sigs):
            dropped.append(c)
            continue
        kept.append(c)
        sigs.append(sh)
    return kept, dropped


def split(convos, rng):
    convos = convos[:]
    rng.shuffle(convos)
    a = round(len(convos) * SPLIT[0])
    b = a + round(len(convos) * SPLIT[1])
    return convos[:a], convos[a:b], convos[b:]


def answer_chars(convos):
    return sum(len(m["content"]) for c in convos for m in c if m["role"] == "assistant")


def with_system(convo, system):
    return {"messages": ([{"role": "system", "content": system}] if system else []) + convo}


def main():
    rng = random.Random(SEED)
    persona_prompt = (HERE / "persona.md").read_text(encoding="utf-8").strip()

    persona = dedupe([c for c in map(clean, parse_persona(HERE / "persona_data.txt")) if c])
    fixed = set()
    if (HERE / "eval_set.json").exists():
        fixed = set(json.loads((HERE / "eval_set.json").read_text(encoding="utf-8"))["openers"])
    persona, near = near_dedupe(persona, fixed)
    if near:
        print(f"Bỏ {len(near)} hội thoại gần trùng:", " | ".join(c[0]["content"][:40] for c in near))
    raw = load_5cd()
    general = dedupe([c for c in map(clean, raw) if c])
    print(f"5CD-AI: {len(raw)} -> {len(general)} sau làm sạch/loại trùng")
    general = [c[:2 * GENERAL_TURNS] for c in general]
    general = [c for c in general
               if all(len(m["content"]) <= GENERAL_MAX_ANSWER for m in c if m["role"] == "assistant")]
    rng.shuffle(general)
    budget = answer_chars(persona) * PERSONA_REPEAT * GENERAL_RATIO
    n = total = 0
    while n < len(general) and total < budget:
        total += answer_chars([general[n]])
        n += 1
    general = general[:n]

    # Chia theo hội thoại TRƯỚC khi lặp, để bản lặp không lọt sang val/test.
    # Bộ đánh giá cố định (eval_set.json) không bao giờ vào train/val: chia phần còn lại, rồi dồn bộ cố định vào test.
    p_tr, p_va, p_te = split([c for c in persona if c[0]["content"] not in fixed], rng)
    p_te += [c for c in persona if c[0]["content"] in fixed]
    g_tr, g_va, g_te = split(general, rng)

    # Dữ liệu nhân vật mang persona prompt; dữ liệu tổng quát (giọng trợ lý) không có system prompt,
    # để mô hình không gắn giọng trợ lý vào Ellie. Khác plan mục 6 (gắn persona cho mọi mẫu) có chủ ý.
    sets = {
        "train": [with_system(c, persona_prompt) for c in p_tr * PERSONA_REPEAT] + [with_system(c, None) for c in g_tr],
        "val": [with_system(c, persona_prompt) for c in p_va] + [with_system(c, None) for c in g_va],
        "test": [with_system(c, persona_prompt) for c in p_te] + [with_system(c, None) for c in g_te],
    }
    OUT.mkdir(exist_ok=True)
    for name, rows in sets.items():
        rng.shuffle(rows)
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    # Dấu phiên bản: notebook in file này ra đầu tiên, nhìn là biết Kaggle đang dùng đúng dữ liệu mới chưa.
    stamp = f"{datetime.now():%Y-%m-%d %H:%M} · {len(persona)} hội thoại nhân vật · train {len(sets['train'])} mẫu"
    (OUT / "version.txt").write_text(stamp + "\n", encoding="utf-8")
    print(f"Phiên bản dữ liệu: {stamp}")
    print(f"Nhân vật: {len(persona)} hội thoại độc nhất -> train {len(p_tr)}×{PERSONA_REPEAT} / val {len(p_va)} / test {len(p_te)}")
    print(f"Tổng quát: train {len(g_tr)} / val {len(g_va)} / test {len(g_te)}")
    tr = sets["train"]
    p_chars = answer_chars(p_tr) * PERSONA_REPEAT
    print(f"Train: {len(tr)} mẫu; chữ trả lời được học: nhân vật {p_chars / (p_chars + answer_chars(g_tr)):.0%}")
    for label, group in (("nhân vật", persona), ("tổng quát", general)):
        n = sorted(sum(len(m["content"]) for m in c) for c in group)
        print(f"Độ dài {label} (ký tự): trung vị {median(n):.0f}, max {n[-1]}")
    if len(persona) < 300:
        print(f"!! Mới có {len(persona)} hội thoại nhân vật; plan cần 300–500 trước khi train thật.")


def selftest():
    p = HERE / "_selftest.txt"
    p.write_text("# c\nU: a\nE: b\ndòng 2\n\nU: x\nE: y\nU: z\nE: w\n", encoding="utf-8")
    try:
        c = parse_persona(p)
    finally:
        p.unlink()
    assert c[0] == [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b\ndòng 2"}]
    assert len(c[1]) == 4
    assert clean([{"role": "assistant", "content": "x"}]) is None                       # không mở đầu bằng user
    assert len(clean([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                      {"role": "user", "content": "c"}])) == 2                           # cắt lượt user cuối
    assert clean([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]) is None  # không có câu đáp
    assert clean([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                  {"role": "assistant", "content": "c"}])[1]["content"] == "b\nc"            # gộp tin liên tiếp
    assert clean([{"role": "user", "content": "a"},
                  {"role": "assistant", "content": "Là một mô hình ngôn ngữ, tôi..."}]) is None
    d = "é"  # 'é' dạng NFD
    assert clean([{"role": "user", "content": d}, {"role": "assistant", "content": "ok"}])[0]["content"] == "é"
    u = lambda s: [{"role": "user", "content": s}, {"role": "assistant", "content": "ok"}]
    assert len(dedupe([u("Chào bạn!"), u("chao ban"), u("khác")])) == 2
    v = lambda q, a: [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    assert len(dedupe([v("em ơi", "Dạ, em nè."), v("em ơi", "Dạ, em nghe nè anh yêu.")])) == 2  # cùng câu hỏi, khác câu đáp
    k, d = near_dedupe([v("nay anh mệt quá em ơi", "Sao vậy anh, kể em nghe đi nha."),
                        v("nay anh mệt quá em ơiii", "Sao vậy anh, kể em nghe đi nhaa."),        # chỉ khác vài chữ
                        v("anh mới thắng giải", "Giỏi quá trời!")])
    assert len(k) == 2 and len(d) == 1
    k, d = near_dedupe([v("nay anh mệt quá em ơiii", "Sao vậy anh, kể em nghe đi nhaa."),
                        v("nay anh mệt quá em ơi", "Sao vậy anh, kể em nghe đi nha.")], keep_first={"nay anh mệt quá em ơi"})
    assert [c[0]["content"] for c in k] == ["nay anh mệt quá em ơi"]                # đoạn đánh giá được giữ
    tr, va, te = split(list(range(100)), random.Random(0))
    assert (len(tr), len(va), len(te)) == (85, 10, 5) and not set(tr) & set(va) | set(te) & set(tr)
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    selftest() if sys.argv[-1] == "--selftest" else main()
