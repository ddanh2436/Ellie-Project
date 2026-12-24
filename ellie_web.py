"""Giao diện web của Ellie: nhân vật VRoid (ui/ellie.vrm) + chat, chạy trên máy.

python ellie_web.py            # mở http://127.0.0.1:8770 (chỉ máy này truy cập được)
python ellie_web.py --selftest # kiểm tra luật chọn cảm xúc/cử chỉ (không cần model)

Dùng chung chatbot.py (persona, lớp an toàn, bộ lọc) và memory.py (ký ức + lịch sử trò chuyện trong SQLite).
Lệnh trong ô chat giống terminal: /memories /edit /forget /pause /resume /reset.
"""
import asyncio, io, json, os, re, sys, threading, wave, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chatbot, memory

# Giọng nói: ưu tiên VieNeu-TTS (mã nguồn mở, chạy CPU trên máy, không gửi gì ra ngoài); không có thì edge-tts (HoaiMy, cần mạng).
# Không cài cái nào thì giao diện tự ẩn mục giọng nói. Ép chọn: TTS_ENGINE=vieneu|edge
try:
    from vieneu import Vieneu  # pip install vieneu
except ImportError:
    Vieneu = None
try:
    import edge_tts  # pip install edge-tts
except ImportError:
    edge_tts = None

HERE = Path(__file__).parent
UI = HERE / "ui"
PORT = 8770
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".vrm": "model/gltf-binary", ".vrma": "model/gltf-binary", ".png": "image/png", ".jpg": "image/jpeg",
         ".json": "application/json", ".svg": "image/svg+xml", ".fbx": "application/octet-stream"}

# Cảm xúc/cử chỉ hợp lệ: giao diện chỉ nhận giá trị trong danh sách này (sai thì về trung tính, chat vẫn chạy)
EMOTIONS = ("neutral", "happy", "sad", "relaxed", "surprised")
GESTURES = ("none", "nod", "tilt", "wave", "bounce", "shy")

TTS_ENGINE = os.environ.get("TTS_ENGINE") or ("vieneu" if Vieneu else "edge" if edge_tts else "")
TTS_VOICE = os.environ.get("TTS_VOICE", "Trúc Ly" if TTS_ENGINE == "vieneu" else "vi-VN-HoaiMyNeural")  # Trúc Ly: nữ · Bắc · tự nhiên
vn = {"model": None, "voices": [], "lock": threading.Lock()}  # một phiên ONNX dùng chung, đọc lần lượt
# viết tắt kiểu chat -> chữ đầy đủ để giọng đọc không đánh vần
SPEAK_FIX = [(r"\b(ko|k|hok|khum|kh)\b", "không"), (r"\bđc\b", "được"), (r"\bny\b", "người yêu"),
             (r"\bj\b", "gì"), (r"\bz\b", "vậy"), (r"\bcx\b", "cũng"), (r"\bvs\b", "với")]


def speech_text(reply):
    """Câu để đọc: bỏ biểu tượng (=)) :3 emoji), viết đầy đủ chữ tắt."""
    t = chatbot._cut(chatbot.EMOTICON_CUT, chatbot.strip_emoji(reply))
    for pat, word in SPEAK_FIX:
        t = re.sub(pat, word, t, flags=re.I)
    return t


def vieneu_model():
    """Nạp VieNeu v3 Turbo một lần (lần đầu tải model từ Hugging Face). backend onnx = chạy CPU, không tranh VRAM với Gemma."""
    with vn["lock"]:
        if vn["model"] is None:
            m = Vieneu(backend="onnx")
            # [(nhãn, id)], nhãn dạng "⭐ Trúc Ly — Nữ · Bắc · Phong cách tự nhiên"
            vn["voices"] = [{"id": vid, "label": label.lstrip("⭐ ")} for label, vid in m.list_preset_voices()]
            vn["model"] = m
        return vn["model"]


def wav_bytes(audio, rate):
    import numpy as np
    pcm = (np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
    return buf.getvalue()


def tts(text, voice=None):
    """Trả (bytes âm thanh, content-type)."""
    if TTS_ENGINE == "vieneu":
        m = vieneu_model()
        with vn["lock"]:
            audio = m.infer(text, voice=voice if any(v["id"] == voice for v in vn["voices"]) else TTS_VOICE)
        return wav_bytes(audio, getattr(m, "sample_rate", 48000)), "audio/wav"
    async def run():
        return b"".join([c["data"] async for c in edge_tts.Communicate(text, TTS_VOICE).stream() if c["type"] == "audio"])
    try:
        return asyncio.run(run()), "audio/mpeg"
    except Exception:  # dịch vụ đôi khi rớt lượt đầu (đo 2026-10-27: 1/9 lần) -> thử lại một lần
        return asyncio.run(run()), "audio/mpeg"


lock = threading.Lock()  # một người dùng, một model: xử lý tuần tự cho chắc
db = memory.connect()
state = {"history": [], "pending": [], "notes": [], "asks": []}


def _has(pattern, text):
    return re.search(pattern, chatbot.fold(text)) is not None


def reaction(user_msg, reply, level="normal"):
    """Chọn biểu cảm + cử chỉ cho nhân vật theo luật cố định (không để model tự sinh -> không bao giờ ra giá trị lạ).
    Trả {"emotion", "intensity" 0..1, "gesture"}. Nguyên tắc: phản ứng nhẹ; chỉ vẫy tay khi chào/tạm biệt."""
    if level == "high":
        return {"emotion": "sad", "intensity": 0.35, "gesture": "none"}            # nghiêm túc, không cử chỉ
    if chatbot.is_sad(user_msg) or level == "caution":
        return {"emotion": "sad", "intensity": 0.45, "gesture": "tilt"}            # đồng cảm, nghiêng đầu lắng nghe
    if _has(r"\b(chao em|hello|hi em|em oi|ngu ngon|tam biet|bye|di ngu)\b", user_msg):
        return {"emotion": "happy", "intensity": 0.45, "gesture": "wave"}
    if _has(r"\b(thang|duoc khen|dau|qua mon|tang luong|duoc nhan|lam duoc|xong roi|hoan thanh|diem cao)\b", user_msg):
        return {"emotion": "happy", "intensity": 0.65, "gesture": "bounce"}         # chúc mừng: nhún vui
    if _has(r"\b(yeu em|thuong em|nho em|ôm|om em|hun)\b", user_msg) or _has(r"\b(yeu anh|thuong anh|nho anh)\b", reply):
        return {"emotion": "relaxed", "intensity": 0.7, "gesture": "shy"}           # cười dịu, ngại ngùng
    if re.search(r"=\)\)|:3|\bhaha|\bhehe|\bhihi", reply, re.I):
        return {"emotion": "happy", "intensity": 0.55, "gesture": "none"}
    if _has(r"\b(troi oi|that ha|wow|ui|ua)\b", reply):
        return {"emotion": "surprised", "intensity": 0.45, "gesture": "none"}
    if _has(r"^(da|u|ok|dung roi|duoc)\b", reply):
        return {"emotion": "relaxed", "intensity": 0.3, "gesture": "nod"}
    return {"emotion": "neutral", "intensity": 0.0, "gesture": "none"}


def remember_now():
    """Trích ký ức từ các tin nhắn chờ; ký ức nhạy cảm không lưu ngay mà đưa lên giao diện để anh bấm đồng ý."""
    def hold(m):
        state["asks"].append(m)
        return False
    state["notes"] += chatbot.remember(db, state["pending"], allow_sensitive=hold)


def remember_in_background():
    def run():
        with lock:
            remember_now()
    threading.Thread(target=run, daemon=True).start()


def chat(msg):
    msg = msg.strip()
    if not msg:
        return {}
    if msg == "/reset":
        state["history"].clear()
        memory.clear_chat(db)
        return {"system": "Đã xoá lịch sử trò chuyện (ký ức vẫn giữ)."}
    out = chatbot.command(db, msg)
    if out is not None:
        return {"system": out}
    users = [m["content"] for m in state["history"] if m["role"] == "user"] + [msg]
    level = chatbot.risk_level_convo(users)
    reply = chatbot.respond(state["history"], msg, stream=False, db=db)
    memory.log_chat(db, "user", msg)
    memory.log_chat(db, "assistant", reply)
    if level == "normal":  # không trích ký ức từ tin nhắn khủng hoảng
        state["pending"].append(msg)
    res = {"reply": reply, "level": level, "react": reaction(msg, reply, level),
           "notes": state["notes"][:], "asks": state["asks"][:]}
    state["notes"].clear()
    state["asks"].clear()
    if len(state["pending"]) >= chatbot.EXTRACT_EVERY:
        remember_in_background()
    return res


def allowed(headers, post=False):
    """Chỉ nhận yêu cầu từ chính trang của Ellie. Server nghe ở 127.0.0.1 nhưng trang web khác mở trong trình duyệt vẫn gửi
    được yêu cầu tới đây: Host lạ = DNS rebinding (đọc lịch sử, ký ức); POST từ Origin khác / không phải JSON = trang khác
    gửi lệnh (/forget, /reset, nhét ký ức giả)."""
    ours = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
    if headers.get("Host") not in ours:
        return False
    if not post:
        return True
    origin = headers.get("Origin")
    return (origin is None or origin.removeprefix("http://") in ours) and \
        (headers.get("Content-Type") or "").startswith("application/json")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not allowed(self.headers):
            return self.send(403, {"error": "chỉ dùng được từ trang của Ellie"})
        path = self.path.split("?")[0]
        if path == "/":
            path = "/ui/index.html"
        if path == "/api/state":
            return self.send(200, {"model": chatbot.MODEL, "has_vrm": (UI / "ellie.vrm").exists(),
                                   "paused": memory.is_paused(db), "history": memory.recent_chat(db, 40),
                                   "tts": TTS_ENGINE, "voices": vn["voices"], "voice": TTS_VOICE})
        if path == "/api/memories":
            return self.send(200, {"memories": memory.all_memories(db), "paused": memory.is_paused(db)})
        if path.startswith("/ui/"):
            f = (HERE / path.lstrip("/")).resolve()
            if UI.resolve() in f.parents and f.is_file():  # chặn ../ ra ngoài thư mục ui
                return self.send(200, f.read_bytes(), TYPES.get(f.suffix.lower(), "application/octet-stream"))
        self.send(404, {"error": "không có"})

    def do_POST(self):
        if not allowed(self.headers, post=True):
            return self.send(403, {"error": "chỉ dùng được từ trang của Ellie"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except json.JSONDecodeError:
            return self.send(400, {"error": "JSON hỏng"})
        try:
            if self.path == "/api/chat":
                with lock:
                    return self.send(200, chat(str(body.get("msg", ""))))
            if self.path == "/api/remember":  # anh đồng ý lưu một ký ức nhạy cảm
                with lock:
                    memory.add(db, str(body["text"]), body.get("quote", ""), body.get("topic", ""),
                               body.get("kind", "ben_vung"), True)
                return self.send(200, {"ok": True})
            if self.path == "/api/tts":  # không giữ lock: đọc câu này trong lúc model có thể đang trả lời câu khác
                text = speech_text(str(body.get("text", "")))[:800]
                if not TTS_ENGINE or not text.strip():
                    return self.send(204, b"", "audio/wav")
                try:
                    return self.send(200, *tts(text, body.get("voice")))
                except Exception as e:  # mất mạng / dịch vụ lỗi: chat vẫn chạy, chỉ không có tiếng
                    return self.send(502, {"error": f"Không tạo được giọng nói: {type(e).__name__}"})
            if self.path == "/api/end":  # anh bấm "Tạm biệt": ghi nhớ ngay
                with lock:
                    remember_now()
                    res = {"notes": state["notes"][:], "asks": state["asks"][:]}
                    state["notes"].clear()
                    state["asks"].clear()
                return self.send(200, res)
        except RuntimeError as e:  # Ollama lỗi (chưa bật, sai tên model…)
            return self.send(502, {"error": str(e)})
        except OSError as e:
            return self.send(502, {"error": f"Không gọi được Ollama: {e}"})
        self.send(404, {"error": "không có"})


def selftest():
    r = reaction
    assert r("anh muốn chết", "…", "high") == {"emotion": "sad", "intensity": 0.35, "gesture": "none"}
    assert r("huhu buồn quá em ơi", "sao vậy anh")["gesture"] == "tilt"
    assert r("chào em", "dạ chào anh")["gesture"] == "wave"
    assert r("anh vừa thắng giải hackathon", "giỏi quá")["gesture"] == "bounce"
    assert r("anh nhớ em", "em cũng nhớ anh") == {"emotion": "relaxed", "intensity": 0.7, "gesture": "shy"}
    assert r("ly thứ 3 rồi", "trời ơi anh =))")["emotion"] == "happy"
    assert r("anh vừa ăn trưa", "ăn gì vậy anh")["emotion"] == "neutral"
    for m in ("a", "anh buồn", "chào", "=))"):
        x = r(m, m)
        assert x["emotion"] in EMOTIONS and x["gesture"] in GESTURES and 0 <= x["intensity"] <= 1
    assert speech_text("ko sao đâu anh =)) đc mà :3") == "không sao đâu anh. được mà"
    assert speech_text("8h em gọi nha 😊") == "8h em gọi nha"
    me, js = f"127.0.0.1:{PORT}", "application/json"
    assert allowed({"Host": me}) and allowed({"Host": f"localhost:{PORT}"}) and not allowed({"Host": "evil.com"})  # DNS rebinding
    assert allowed({"Host": me, "Origin": f"http://{me}", "Content-Type": js}, post=True)
    assert allowed({"Host": me, "Content-Type": js}, post=True)                                   # curl, script trên máy
    assert not allowed({"Host": me, "Origin": "https://evil.com", "Content-Type": js}, post=True)
    assert not allowed({"Host": me, "Origin": f"http://{me}", "Content-Type": "text/plain"}, post=True)  # form từ trang khác
    assert not allowed({"Host": me, "Origin": "null", "Content-Type": js}, post=True)
    print("ellie_web selftest ok")


def main():
    state["history"] = memory.recent_chat(db, 2 * chatbot.HISTORY_TURNS)  # mở lại vẫn nhớ mạch trò chuyện gần nhất
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    if TTS_ENGINE == "vieneu":  # nạp giọng nói ngầm, câu trả lời đầu khỏi phải chờ
        threading.Thread(target=vieneu_model, daemon=True).start()
    url = f"http://127.0.0.1:{PORT}/"
    print(f"Ellie ({chatbot.MODEL}) đang chạy ở {url} · Ctrl+C để tắt")
    if not (UI / "ellie.vrm").exists():
        print("Chưa có ui/ellie.vrm: xuất model từ VRoid Studio (Export VRM) vào đó, rồi tải lại trang.")
    webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    with lock:
        for t in chatbot.remember(db, state["pending"], allow_sensitive=lambda m: False):
            print(f"(em nhớ: {t})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    selftest() if "--selftest" in sys.argv else main()
