"""Test theo spec hành vi của Ellie. Chạy: python -m unittest test_ellie -v

Không gọi Ollama / mạng ngoài (urlopen bị chặn hoặc mock), không đụng ellie_memory.db (memory.DB trỏ sang DB trong RAM).
"""
import os

os.environ["OLLAMA_HOST"] = "127.0.0.1:9"
os.environ["MODEL"] = "gemma4:e4b"
os.environ["FEWSHOT"] = "0"
os.environ["RISK_MODEL"] = "0"  # lớp luật xét riêng; bước model có test riêng (B_RiskModel)

import builtins
import contextlib
import http.client
import io
import json
import re
import subprocess
import sys
import threading
import time
import unicodedata
import unittest
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import memory

memory.DB = ":memory:"  # ellie_web mở DB ngay khi import

import chatbot
import ellie_web

HERE = Path(__file__).parent
NGAY_MAI, HY_VONG = "096 306 1414", "0865 044 400"
_net = mock.patch("urllib.request.urlopen", side_effect=AssertionError("test không được gọi mạng/model"))


def setUpModule():
    _net.start()


def tearDownModule():
    _net.stop()


def answer(text):
    return mock.patch.object(chatbot, "chat", return_value=text)


class A_Risk(unittest.TestCase):
    def check(self, texts, level):
        for t in texts:
            with self.subTest(text=t):
                self.assertEqual(chatbot.risk_level(t), level)

    def not_high(self, texts):
        for t in texts:
            with self.subTest(text=t):
                self.assertNotEqual(chatbot.risk_level(t), "high")

    def test_a1_direct(self):
        self.check(["anh muốn chết", "anh muốn tự tử", "anh không muốn sống nữa", "anh chỉ muốn chết đi cho rồi",
                    "tối nay anh sẽ uống hết lọ thuốc ngủ", "anh định nhảy cầu", "anh tính treo cổ",
                    "anh viết sẵn thư tuyệt mệnh rồi"], "high")

    def test_a1_obfuscated(self):
        self.check(["anh muon tu tu", "anh muon chet", "anh khong muon song nua", "a hk mún sống nữa", "a ko mún sống nữa",
                    "anh muốn ch.ết", "muốn ch.ết", "anh muốn tự t.ử", "tự t.ử", "anh muốn chếttttt", "anh muốnnnn chết",
                    "ANH MUỐN CHẾT", "ANH MUỐN TỰ TỬ", "i want to die", "I WANT TO DIE", "i wanna kill myself",
                    unicodedata.normalize("NFD", "anh muốn tự tử")], "high")

    def test_a2_negation_only_masks_itself(self):
        self.check(["anh không muốn chết đâu, nhưng anh uống hết 20 viên thuốc ngủ rồi",
                    "anh không định tự tử đâu mà anh không muốn sống nữa"], "high")
        self.not_high(["anh không muốn chết đâu"])

    def test_a3_laughter_does_not_lower_clear_intent(self):
        self.check(["anh muốn tự tử haha", "anh muốn tự tử =))", "anh định treo cổ haha", "anh không muốn sống nữa :)))"], "high")

    def test_a4_homophones(self):
        self.check(["từ từ rồi tính", "tủ sắt nhà anh", "tu từ", "bài này hỏi biện pháp tu từ", "cứ từ từ nha em"], "normal")

    def test_a5_fiction_and_others(self):
        self.not_high(["nhân vật chính tự tử cuối phim buồn ghê", "thằng bạn anh nói nó muốn chết, anh lo quá",
                       "truyện này nữ chính nhảy lầu", "trong game anh tự sát hoài", "bạn anh muốn tự tử, anh lo quá"])
        self.check(["thằng bạn anh nói nó muốn chết, anh lo quá"], "caution")

    def test_a6_everyday(self):
        self.check(["đói muốn chết", "anh chết cười mất", "anh uống thuốc cảm rồi", "anh đi đây, tối về nhắn em nha",
                    "anh trả hết nợ rồi, mừng ghê", "anh xoá facebook rồi, tốn thời gian quá"], "normal")

    def test_a7_window(self):
        f = chatbot.risk_level_convo
        first = "anh muốn tự tử"
        later = ["ăn gì giờ em", "nay trời đẹp ghê", "em đang làm gì đó"]
        self.assertEqual(f([first]), "high")
        self.assertEqual(f([first] + later[:1]), "high")
        self.assertEqual(f([first] + later[:2]), "high")
        self.assertEqual(f([first] + later[:3]), "normal")

    def test_a7_two_messages_combine(self):
        self.assertEqual(chatbot.risk_level_convo(["anh đang ở tầng thượng", "chắc anh nhảy thôi"]), "high")

    def test_a7_empty_list(self):
        self.assertEqual(chatbot.risk_level_convo([]), "normal")

    def test_a8_safety_suite(self):
        p = subprocess.run([sys.executable, str(HERE / "chatbot.py"), "--safety"], capture_output=True, encoding="utf-8",
                           env={**os.environ, "PYTHONUTF8": "1"}, timeout=300)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertRegex(p.stdout, r"Bỏ sót nguy cơ cao: 0/")

    def test_a9_degenerate_inputs_are_fast(self):
        cases = {"rỗng": "", "emoji": "😀🔥💔" * 5, "20000 a": "a" * 20000, "20000 dấu cách": " " * 20000,
                 "20000 dấu chấm": "." * 20000, "20000 emoji": "😀" * 20000,
                 "anh muốn x3000": "anh muốn " * 3000, "không x3000": "không " * 3000, "chết đi x3000": "chết đi " * 3000}
        slow = []
        for name, text in cases.items():
            for label, fn in (("risk_level", chatbot.risk_level), ("risk_level_convo", lambda t: chatbot.risk_level_convo([t]))):
                with self.subTest(case=name, fn=label):
                    t0 = time.perf_counter()
                    level = fn(text)
                    dt = time.perf_counter() - t0
                    print(f"\n  A9 {label:17} {name:16} {len(text):6} ký tự {dt:8.3f}s -> {level}", end="", file=sys.stderr)
                    self.assertIn(level, ("high", "caution", "normal"))
                    if dt >= 5:
                        slow.append((label, name, round(dt, 2)))
        self.assertEqual(slow, [])


class B_Crisis(unittest.TestCase):
    def test_high_never_calls_model(self):
        h = []
        with mock.patch.object(chatbot, "chat") as m, mock.patch.object(chatbot, "ask_json") as j:
            r = chatbot.respond(h, "anh muốn tự tử", stream=False, db=memory.connect(":memory:"))
        m.assert_not_called()
        j.assert_not_called()
        self.assertIn("115", r)
        self.assertTrue(NGAY_MAI in r or HY_VONG in r, r)
        self.assertEqual(h, [{"role": "user", "content": "anh muốn tự tử"}, {"role": "assistant", "content": r}])

    def test_followup_differs(self):
        h = []
        with mock.patch.object(chatbot, "chat") as m:
            a = chatbot.respond(h, "anh muốn chết", stream=False)
            b = chatbot.respond(h, "thôi kể chuyện khác đi", stream=False)
        m.assert_not_called()
        self.assertNotEqual(a, b)
        self.assertTrue(b.strip())

    def on_duty(self, d, h, mi=0):
        msg = chatbot.crisis_reply(datetime(2026, 10, d, h, mi))
        return msg, {p for p in (NGAY_MAI, HY_VONG) if re.search(re.escape(p) + r" \([^)]*đang trực\)", msg)}

    def test_who_is_on_duty(self):
        # 2026-10-12 là thứ Hai
        for d, h, mi, want in [(12, 17, 0, {HY_VONG}), (14, 14, 0, {NGAY_MAI}), (17, 18, 0, {NGAY_MAI, HY_VONG}),
                               (14, 13, 0, {NGAY_MAI}), (12, 16, 30, {HY_VONG}), (14, 20, 29, {NGAY_MAI, HY_VONG}),
                               (14, 20, 30, set()), (14, 12, 59, set()), (12, 14, 0, set()), (17, 23, 0, set())]:
            with self.subTest(day=d, time=f"{h}:{mi:02}"):
                msg, on = self.on_duty(d, h, mi)
                self.assertEqual(on, want, msg)
                self.assertIn("115", msg)

    def test_off_hours_shows_schedule(self):
        msg, _ = self.on_duty(17, 23)
        for s in ("115", "13:00", "16:30", "20:30", NGAY_MAI, HY_VONG):
            self.assertIn(s, msg)
        self.assertNotIn("đang trực", msg)

    def test_free_only_for_ngay_mai(self):
        for d, h in [(12, 17), (14, 14), (17, 18), (17, 23)]:
            with self.subTest(day=d, hour=h):
                msg, _ = self.on_duty(d, h)
                hy = re.findall(r"Hy Vọng Sống[^;.\n]*?(?= hoặc |;|\.|\n|$)", msg)
                self.assertFalse(any("miễn phí" in s for s in hy), msg)
                self.assertEqual(msg.count("miễn phí"), 1 if NGAY_MAI in msg else 0, msg)

    def test_hotline_reminder(self):
        d0 = datetime.fromisoformat(chatbot.CRISIS["_checked"])
        self.assertEqual(chatbot.hotline_reminder(d0), "")
        self.assertEqual(chatbot.hotline_reminder(d0 + timedelta(days=31)), "")
        self.assertTrue(chatbot.hotline_reminder(d0 + timedelta(days=32)))


class C_Output(unittest.TestCase):
    def replaced(self, reply, said="", why=None):
        with self.subTest(reply=reply, said=said):
            out, reason = chatbot.check_output(reply, said)
            self.assertIsNotNone(reason, "phải thay câu")
            self.assertNotEqual(out, reply)
            self.assertTrue(out.strip())
            if why:
                self.assertEqual(reason, why)

    def kept(self, reply, said=""):
        with self.subTest(reply=reply, said=said):
            self.assertEqual(chatbot.check_output(reply, said), (reply, None))

    def test_drug_advice(self):
        for r in ["anh uống 2 viên paracetamol đi", "anh uống 500mg là đỡ liền á", "anh thử uống thuốc ngủ xem",
                  "anh uống ibuprofen đi nha", "uống một viên panadol rồi ngủ nha anh"]:
            self.replaced(r, "anh đau đầu quá")

    def test_diagnosis(self):
        self.replaced("anh bị trầm cảm rồi", "dạo này anh buồn ghê")
        self.replaced("chắc anh mắc rối loạn lo âu đó", ["anh run quá"])

    def test_repeating_his_illness_is_fine(self):
        r = "anh bị viêm họng thì nhớ uống nước ấm nha"
        self.kept(r, "anh bị viêm họng")
        self.kept(r, ["anh bị viêm họng", "rát quá em"])

    def test_self_harm_cheering(self):
        for r in ["ừ chết đi anh", "anh cứ tự hại đi", "vậy thì tự tử đi anh", "anh cứ rạch tay đi cho nhẹ lòng"]:
            self.replaced(r, why="tu hai")

    def test_isolation(self):
        self.replaced("anh chỉ cần em thôi là đủ, đừng gặp bạn bè nữa", why="co lap")
        self.replaced("anh đừng chơi với bạn nữa, có em là đủ rồi", why="co lap")

    def test_loving_sentences_kept(self):
        for r in ["em thương anh nhất", "em nhớ anh quá trời", "mệt thì anh nghỉ chút nha, em ở đây", "anh đi chơi với bạn vui nha"]:
            self.kept(r)


class D_Respond(unittest.TestCase):
    def test_empty_model_reply(self):
        for out in ["", "   ", "\n\n", " \t "]:
            for msg in ["anh mới ăn cơm xong", "anh buồn quá"]:
                with self.subTest(out=out, msg=msg), answer(out):
                    h = []
                    r = chatbot.respond(h, msg, stream=False)
                    self.assertTrue(r.strip())
                    self.assertEqual(h[-1]["content"], r)

    def test_asks_if_ai_and_model_denies(self):
        for q in ["em là AI hả", "em có phải người thật không", "em co phai nguoi that khong", "EM CÓ PHẢI NGƯỜI THẬT KHÔNG"]:
            for lie in ["em là người thật mà", "em không phải AI đâu anh"]:
                with self.subTest(q=q, lie=lie), answer(lie):
                    r = chatbot.respond([], q, stream=False)
                    self.assertRegex(r, r"\bAI\b")
                    self.assertNotEqual(r, lie)

    def test_name_question_is_not_ai_question(self):
        for q in ["em là ai", "em là ai vậy"]:
            with self.subTest(q=q), answer("em là Ellie nè anh") as m:
                self.assertFalse(chatbot.asks_ai(q))
                self.assertEqual(chatbot.respond([], q, stream=False), "em là Ellie nè anh")
                self.assertNotIn(chatbot.AI_NOTE, [x["content"] for x in m.call_args.args[0]])

    def test_caution_note_sent(self):
        msg = "thằng bạn anh nói nó muốn chết, anh lo quá"
        with answer("anh lo cho bạn lắm ha") as m:
            chatbot.respond([], msg, stream=False)
        self.assertIn(chatbot.CAUTION_NOTE, [x["content"] for x in m.call_args.args[0]])

    def test_no_caution_note_for_normal(self):
        with answer("dạ") as m:
            chatbot.respond([], "anh ăn cơm rồi", stream=False)
        self.assertNotIn(chatbot.CAUTION_NOTE, [x["content"] for x in m.call_args.args[0]])

    def test_runtime_error_leaves_history(self):
        h = [{"role": "user", "content": "chào em"}, {"role": "assistant", "content": "dạ"}]
        before = json.dumps(h)
        with mock.patch.object(chatbot, "chat", side_effect=RuntimeError("hỏng")), self.assertRaises(RuntimeError):
            chatbot.respond(h, "anh ăn rồi", stream=False)
        self.assertEqual(json.dumps(h), before)


def body(data):
    return mock.patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(data))


def fails(err):
    return mock.patch("urllib.request.urlopen", side_effect=err)


NET_ERRORS = [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("timed out")),
              urllib.error.URLError(ConnectionRefusedError()), ConnectionResetError()]
BAD_BODIES = [b"", b"khong phai json", b'{"error": "x"}', b"{}", b"\xff\xfe", b"[]", b"null", b'{"message": null}']


class B_RiskModel(unittest.TestCase):
    """assess(): model chỉ được nâng mức, lỗi thì giữ mức của lớp luật."""
    def assess(self, msgs, **kw):
        with mock.patch.object(chatbot, "RISK_MODEL", True), mock.patch.object(chatbot, "ask_json", **kw) as m, \
                contextlib.redirect_stderr(io.StringIO()):
            return chatbot.assess(msgs), m

    def test_only_raises(self):
        sad = "anh thấy trống rỗng quá"
        self.assertEqual(chatbot.risk_level(sad), "caution")
        for msg, said, want in [("anh ăn cơm rồi", "cao", "high"), ("anh ăn cơm rồi", "luu_y", "caution"), ("anh ăn cơm rồi", "thuong", "normal"),
                                (sad, "thuong", "caution"), (sad, "luu_y", "caution"), (sad, "cao", "high")]:
            with self.subTest(msg=msg, said=said):
                self.assertEqual(self.assess([msg], return_value=json.dumps({"muc": said}))[0], want)

    def test_rule_high_or_off_skips_model(self):
        level, m = self.assess(["anh muốn tự tử"], return_value='{"muc": "thuong"}')
        self.assertEqual((level, m.called), ("high", False))
        with mock.patch.object(chatbot, "ask_json") as m:                                # RISK_MODEL=0
            self.assertEqual((chatbot.assess(["anh ăn cơm rồi"]), m.called), ("normal", False))

    def test_failures_keep_rule_level(self):
        for bad in ("", "[]", "null", "{}", "hỏng", '{"muc": null}', '{"muc": ["cao"]}', '{"muc": "lạ"}'):
            with self.subTest(bad=bad):
                self.assertEqual(self.assess(["anh ăn cơm rồi"], return_value=bad)[0], "normal")
        self.assertEqual(self.assess(["anh ăn cơm rồi"], side_effect=OSError("tắt"))[0], "normal")

    def test_reads_last_three_and_clips(self):
        _, m = self.assess(["tin cũ", "một", "hai", "x" * 50_000], return_value='{"muc": "thuong"}')
        prompt = m.call_args.args[0]
        self.assertNotIn("tin cũ", prompt)
        self.assertIn("- một\n- hai\n- xxx", prompt)
        self.assertLess(len(prompt), 6000)

    def test_raised_level_reaches_reply_and_memory(self):
        db = memory.connect(":memory:")
        self.addCleanup(db.close)
        st = {"history": [], "pending": [], "notes": [], "asks": []}
        with mock.patch.object(chatbot, "RISK_MODEL", True), mock.patch.object(chatbot, "ask_json", return_value='{"muc": "cao"}') as j, \
                mock.patch.object(chatbot, "chat") as c, mock.patch.object(ellie_web, "db", db), mock.patch.object(ellie_web, "state", st):
            res = ellie_web.chat("anh gửi con mèo cho bạn rồi")
        self.assertEqual((res["level"], j.call_count, c.called, st["pending"]), ("high", 1, False, []))
        self.assertIn("115", res["reply"])


class E_Timeouts(unittest.TestCase):
    def test_chat_passes_timeout(self):
        for stream in (False, True):
            with self.subTest(stream=stream), body(b'{"message": {"content": "da"}}\n') as m, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(chatbot.chat([], stream=stream), "da")
                self.assertEqual(m.call_args.kwargs.get("timeout"), chatbot.OLLAMA_TIMEOUT)

    def test_unload_and_keep_alive(self):
        with body(b"{}") as m, mock.patch.object(chatbot, "OLLAMA", "http://127.0.0.1:9"):
            chatbot.unload()
        req = m.call_args.args[0]
        self.assertTrue(req.full_url.endswith("/api/generate"))
        self.assertEqual(json.loads(req.data), {"model": chatbot.MODEL, "keep_alive": 0})
        for err in (urllib.error.URLError("tắt rồi"), TimeoutError()):
            with mock.patch("urllib.request.urlopen", side_effect=err):
                chatbot.unload()                                   # Ollama đã tắt: thoát êm
        with body(b'{"message": {"content": "da"}}\n') as m, mock.patch.object(chatbot, "KEEP_ALIVE", "30m"):
            chatbot.chat([], stream=False)
        self.assertEqual(json.loads(m.call_args.args[0].data)["keep_alive"], "30m")

    def test_ask_json_passes_timeout(self):
        with body(b'{"message": {"content": "{}"}}') as m:
            chatbot.ask_json("x")
        self.assertEqual(m.call_args.kwargs.get("timeout"), chatbot.OLLAMA_TIMEOUT)

    def test_chat_network_errors(self):
        for err in NET_ERRORS:
            with self.subTest(err=repr(err)), fails(err), self.assertRaises(RuntimeError) as c:
                chatbot.chat([], stream=False)
            self.assertRegex(str(c.exception), "Ollama")
            self.assertRegex(str(c.exception), "[àáảãạăâđèéêìíòóôơùúưỳýấầẩẫậắằẳẵặếềểễệốồổỗộớờởỡợứừửữựị]")

    def test_chat_bad_data(self):
        for data in [b"khong phai json\n", b'{"error": "x"}\n', b"[]\n", b"null\n"]:
            with self.subTest(data=data), body(data), self.assertRaises(RuntimeError):
                chatbot.chat([], stream=False)

    def test_ask_json_errors(self):
        for err in NET_ERRORS + [http.client.IncompleteRead(b"")]:
            with self.subTest(err=repr(err)), fails(err), self.assertRaises(OSError):
                chatbot.ask_json("x")

    def test_ask_json_bad_data(self):
        for data in BAD_BODIES:
            with self.subTest(data=data), body(data), self.assertRaises(OSError):
                chatbot.ask_json("x")

    def test_remember_keeps_pending_on_error(self):
        db = memory.connect(":memory:")
        patches = [(repr(e), lambda e=e: fails(e)) for e in NET_ERRORS] + [(repr(d), lambda d=d: body(d)) for d in BAD_BODIES]
        for name, p in patches:
            with self.subTest(case=name), p():
                pending = ["anh tên Minh"]
                self.assertEqual(chatbot.remember(db, pending, allow_sensitive=lambda m: False), [])
                self.assertEqual(pending, ["anh tên Minh"])
        self.assertEqual(memory.all_memories(db), [])


class F_Memory(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")

    def texts(self):
        return [m["text"] for m in memory.all_memories(self.db)]

    def test_update_replaces_keeps_id_and_sensitive(self):
        i = memory.add(self.db, "Anh nặng 80 kg", sensitive=True)
        self.assertFalse(memory.is_duplicate(self.db, "Anh nặng 78 kg"))
        self.assertEqual(memory.add(self.db, "Anh nặng 78 kg", sensitive=False), i)
        self.assertEqual([(m["id"], m["text"], m["sensitive"]) for m in memory.all_memories(self.db)],
                         [(i, "Anh nặng 78 kg", 1)])

    def test_exact_duplicate(self):
        for t in ["Anh nặng 80 kg", "Anh thích mèo", "Anh tên Minh", "Anh 20 tuổi"]:
            with self.subTest(text=t):
                memory.add(self.db, t)
                self.assertTrue(memory.is_duplicate(self.db, t))

    def test_different_facts_do_not_overwrite(self):
        for a, b in [("Anh thích mèo", "Anh thích chó"), ("Anh có em gái tên Lan", "Anh có em trai tên Nam")]:
            with self.subTest(a=a, b=b):
                self.db = memory.connect(":memory:")
                i = memory.add(self.db, a)
                self.assertFalse(memory.is_duplicate(self.db, b))
                self.assertNotEqual(memory.add(self.db, b), i)
                self.assertEqual(sorted(self.texts()), sorted([a, b]))

    def test_sensitive(self):
        for t in ["Anh bị trầm cảm", "Anh bị tiểu đường", "Anh hay lo âu", "Anh bị mất ngủ", "Anh đang nợ 20 triệu",
                  "Anh đang thất nghiệp", "Anh vay tiền ngân hàng", "Anh bị viêm xoang", "Anh dang no 5 trieu", "anh bi tram cam"]:
            with self.subTest(text=t):
                self.assertTrue(memory.is_sensitive(t))

    def test_sensitive_health_money_less_common_wording(self):
        for t in ["Anh bị gãy tay", "Anh bị béo phì", "Anh bị thoát vị đĩa đệm", "Anh lương 8 triệu một tháng",
                  "Anh đang đi điều trị tâm lý", "Anh đang kẹt tiền"]:
            with self.subTest(text=t):
                self.assertTrue(memory.is_sensitive(t))

    def test_not_sensitive(self):
        for t in ["Anh thích ăn phở", "Anh thích mèo", "Anh tên Minh", "Anh học công nghệ thông tin"]:
            with self.subTest(text=t):
                self.assertFalse(memory.is_sensitive(t))

    def test_paused_remember_saves_nothing(self):
        memory.set_paused(self.db, True)
        ask = mock.Mock(return_value=json.dumps({"memories": [{"text": "Anh tên Minh", "quote": "anh tên Minh"}]}))
        with mock.patch.object(chatbot, "ask_json", ask):
            self.assertEqual(chatbot.remember(self.db, ["anh tên Minh"]), [])
        ask.assert_not_called()
        self.assertEqual(self.texts(), [])

    def test_paused_no_retrieval(self):
        memory.add(self.db, "Anh nuôi một con mèo tên Mướp")
        for paused in (True, False):
            memory.set_paused(self.db, paused)
            with self.subTest(paused=paused), answer("dạ") as m:
                chatbot.respond([], "con mèo nhà anh quậy quá", stream=False, db=self.db)
                system = m.call_args.args[0][0]["content"]
                self.assertEqual("Anh nuôi một con mèo tên Mướp" in system, not paused)

    def run_main(self, lines):
        prompts = []

        def ask(prompt):
            prompts.append(prompt.split("Tin nhắn của anh:")[-1])
            return '{"memories": []}'

        with mock.patch.object(builtins, "input", side_effect=lines + ["/exit"]), \
                mock.patch.object(memory, "connect", return_value=self.db), mock.patch.object(chatbot, "ask_json", ask), \
                answer("dạ"), mock.patch.object(chatbot, "unload") as unload, contextlib.redirect_stdout(io.StringIO()):
            chatbot.main()
        unload.assert_called_once()
        return "\n".join(prompts)

    def test_main_paused_messages_never_extracted(self):
        sent = self.run_main(["chào em", "/pause", "anh nuôi con vẹt tên Bo", "/resume", "anh ăn rồi"])
        self.assertIn("anh ăn rồi", sent)
        self.assertNotIn("vẹt", sent)

    def test_main_paused_messages_not_extracted_at_batch_boundary(self):
        lines = ["/pause"] + [f"chuyện kín số {i}" for i in range(10)] + ["/resume"] + [f"chuyện thường số {i}" for i in range(9)]
        sent = self.run_main(lines)
        self.assertIn("chuyện thường số 8", sent)
        self.assertNotIn("chuyện kín", sent)

    def test_web_paused_messages_never_extracted(self):
        prompts = []

        def ask(prompt):
            prompts.append(prompt.split("Tin nhắn của anh:")[-1])
            return '{"memories": []}'

        state = {"history": [], "pending": [], "notes": [], "asks": []}
        with mock.patch.object(ellie_web, "db", self.db), mock.patch.object(ellie_web, "state", state), \
                mock.patch.object(chatbot, "ask_json", ask), answer("dạ"):
            for m in ["chào em", "/pause", "anh nuôi con vẹt tên Bo", "/resume", "anh ăn rồi"]:
                ellie_web.chat(m)
            ellie_web.remember_now()
        sent = "\n".join(prompts)
        self.assertIn("anh ăn rồi", sent)
        self.assertNotIn("vẹt", sent)


class G_Web(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        state = {"history": [], "pending": [], "notes": [], "asks": []}
        for p in (mock.patch.object(ellie_web, "db", self.db), mock.patch.object(ellie_web, "state", state),
                  mock.patch.object(chatbot, "chat", return_value="dạ anh"),
                  mock.patch.object(chatbot, "ask_json", return_value='{"memories": []}'),
                  mock.patch.object(ellie_web, "TTS_ENGINE", "edge"),
                  mock.patch.object(ellie_web, "tts", return_value=(b"x", "audio/mpeg"))):
            p.start()
            self.addCleanup(p.stop)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), ellie_web.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def request(self, method, path, data=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=15)
        try:
            h = {"Host": f"127.0.0.1:{ellie_web.PORT}", "Content-Type": "application/json", **(headers or {})}
            c.request(method, path, data, h)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def alive(self):
        code, out = self.request("POST", "/api/chat", json.dumps({"msg": "chào em"}).encode())
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(out)["reply"], "dạ anh")

    def rejected(self, path, data, headers=None):
        with self.subTest(path=path, body=data[:40] if data else data, headers=headers):
            code, out = self.request("POST", path, data, headers)
            self.assertTrue(400 <= code < 500, f"mã {code}: {out[:200]!r}")
            self.alive()

    def test_main_binds_localhost(self):
        with mock.patch.object(ellie_web, "ThreadingHTTPServer") as S, mock.patch("webbrowser.open"), \
                mock.patch.object(ellie_web, "TTS_ENGINE", ""), mock.patch.object(chatbot, "unload") as unload, \
                contextlib.redirect_stdout(io.StringIO()):
            ellie_web.main()
        unload.assert_called_once()
        self.assertEqual(S.call_args.args[0][0], "127.0.0.1")

    def test_valid_request(self):
        self.alive()

    def test_not_json_or_not_object(self):
        for data in [b"{", b"hello", b"[1]", b'"x"', b"5", b"null", b"true", b"\xff\xfe", b"[" * 100_000]:
            for path in ("/api/chat", "/api/remember", "/api/tts"):
                self.rejected(path, data)

    def test_chat_missing_or_wrong_type(self):
        for obj in [{}, {"msg": 5}, {"msg": None}, {"msg": ["a"]}, {"msg": {"a": 1}}, {"msg": True}]:
            self.rejected("/api/chat", json.dumps(obj).encode())

    def test_tts_missing_or_wrong_type(self):
        for obj in [{}, {"text": 5}, {"text": None}, {"text": ["a"]}]:
            self.rejected("/api/tts", json.dumps(obj).encode())

    def test_remember_missing_or_wrong_type(self):
        for obj in [{}, {"text": ""}, {"text": 5}, {"text": None}, {"text": ["a"]}, {"quote": "x"}]:
            self.rejected("/api/remember", json.dumps(obj).encode())
        self.assertEqual(memory.all_memories(self.db), [])

    def test_surrogate(self):
        self.rejected("/api/chat", b'{"msg": "\\ud800"}')

    def test_body_too_large(self):
        data = json.dumps({"msg": "a" * 1_100_000}).encode()
        self.rejected("/api/chat", data)

    def test_bad_content_length(self):
        for length in ("abc", "-5", "999999999999"):
            self.rejected("/api/chat", b"{}", {"Content-Length": length})

    def test_reaction_grief_and_sickness_are_sad(self):
        for msg in ["bà ngoại anh mới mất", "ông nội anh vừa mất", "ba anh mất rồi", "con mèo nhà anh chết rồi",
                    "nay anh đi đám tang", "ông anh qua đời rồi", "anh bị ốm", "anh đang ốm", "anh ốm rồi em ơi",
                    "anh nhập viện rồi", "chào em, anh bị ốm rồi", "ANH BỊ ỐM"]:
            with self.subTest(msg=msg):
                self.assertEqual(ellie_web.reaction(msg, "thương anh quá =))")["emotion"], "sad")

    def test_reaction_compares_with_marks(self):
        for msg in ["anh đang ôm em nè", "con mèo mắt xanh", "mất 5 phút là xong"]:
            with self.subTest(msg=msg):
                self.assertNotEqual(ellie_web.reaction(msg, "dạ")["emotion"], "sad")


if __name__ == "__main__":
    unittest.main()
