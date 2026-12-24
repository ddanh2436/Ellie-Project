"""Đo hiệu năng Ellie trên laptop (Plan mục 10): thời gian tới chữ đầu, token/giây, VRAM sau 30 lượt (num_ctx 4096).

python bench.py            # 30 lượt, dùng persona + model như chatbot.py (MODEL=... để đổi model)
"""
import json, statistics, subprocess, sys, time, urllib.request

import chatbot

TURNS = 30
PROMPTS = ["nay anh mệt quá", "deadline dí 3 môn luôn", "mà thôi kể chuyện vui đi", "hôm nay anh được thầy khen",
           "anh nên học tiếng Anh hay tiếng Nhật", "tối nay ăn gì ta", "liệt kê vài món ăn sáng dễ làm",
           "em thích phim gì", "anh nhớ em", "cuối tuần đi đâu chơi nhỉ"]


def one_turn(messages):
    """Gửi một lượt (stream), trả (thời gian tới chữ đầu, token/giây, câu trả lời)."""
    body = {"model": chatbot.MODEL, "messages": messages, "stream": True, "think": False,
            "options": {"temperature": 0.5, "top_p": 0.9, "repeat_penalty": 1.1, "num_ctx": 4096}}
    req = urllib.request.Request(f"{chatbot.OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, out, last = time.time(), None, [], {}
    with urllib.request.urlopen(req) as r:
        for line in r:
            last = json.loads(line)
            piece = last.get("message", {}).get("content", "")
            if piece and first is None:
                first = time.time() - t0
            out.append(piece)
    tps = last["eval_count"] / (last["eval_duration"] / 1e9) if last.get("eval_duration") else 0
    return first or 0, tps, "".join(out)


def vram_mib():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()[0])
    except (OSError, IndexError, ValueError):
        return -1


def main():
    history, ttft, tps = [], [], []
    print(f"Model {chatbot.MODEL} · {TURNS} lượt · num_ctx 4096")
    for i in range(TURNS):
        msg = PROMPTS[i % len(PROMPTS)]
        msgs = [{"role": "system", "content": chatbot.PERSONA}] + history[-2 * chatbot.HISTORY_TURNS:] + [{"role": "user", "content": msg}]
        f, s, reply = one_turn(msgs)
        history += [{"role": "user", "content": msg}, {"role": "assistant", "content": reply}]
        ttft.append(f); tps.append(s)
        print(f"  lượt {i + 1:2}: chữ đầu {f:5.2f}s · {s:5.1f} token/s")
    warm = ttft[1:]  # lượt 1 gồm cả thời gian nạp model
    print(f"\nLượt 1 (gồm nạp model): {ttft[0]:.1f}s")
    print(f"Chữ đầu (lượt 2–{TURNS}): trung vị {statistics.median(warm):.2f}s · chậm nhất {max(warm):.2f}s")
    print(f"Tốc độ sinh: trung vị {statistics.median(tps):.1f} token/s")
    print(f"VRAM sau {TURNS} lượt: {vram_mib()} MiB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
