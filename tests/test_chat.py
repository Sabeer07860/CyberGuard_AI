"""Exercise real Flask-SocketIO clients with an isolated persistence boundary."""
import unittest
from unittest.mock import MagicMock, patch

from config import Config

with patch.object(Config, "SECRET_KEY", "test-session-only"):
    import app as chat


class ChatTests(unittest.TestCase):
    def setUp(self):
        chat._RATE_LIMIT_BUCKETS.clear()
        chat._RECENT_CHAT_BUFFER.clear()
        self.db = self.enterContext(patch.object(chat, "query_db", return_value=None))
        self.enterContext(patch.object(chat, "get_user_preferences", return_value={
            "onlineStatus": False, "notifMessage": False,
        }))
        self.enterContext(patch.object(chat, "are_friends", return_value=True))

    def connect(self, username):
        browser = chat.app.test_client()
        with browser.session_transaction() as session:
            session["username"] = username
            session["user_id"] = 1
        client = chat.socketio.test_client(chat.app, flask_test_client=browser)
        self.assertTrue(client.is_connected())
        self.addCleanup(client.disconnect)
        return client

    def row(self, text, receiver="alice_bob"):
        return {"id": 7, "message": text, "sender": "sam", "receiver": receiver,
                "created_at": None, "read_at": None, "delivered_at": None, "message_type": "text"}

    def test_warning_delivers_only_to_intended_private_room(self):
        sender = self.connect("sam")
        recipient = self.connect("alice_bob")
        other = self.connect("alice")
        other.emit("join_chat", {"username": "bob"})
        self.db.side_effect = [7, self.row("check this")]
        try:
            with patch.object(chat, "predict_aggression", return_value={"action": "WARN", "blocked": False}):
                sender.emit("send_message", {"receiver": "alice_bob", "message": "check this"})
            self.assertEqual([e["name"] for e in sender.get_received()], ["message_sent", "message_warning"])
            self.assertEqual([e["name"] for e in recipient.get_received()], ["receive_message"])
            self.assertEqual(other.get_received(), [])
        finally:
            self.db.side_effect = None

    def test_block_only_delivers_placeholder(self):
        sender = self.connect("sam")
        recipient = self.connect("alice_bob")
        placeholder = self.row("Message blocked due to privacy.")
        with patch.object(chat, "persist_blocked_message", return_value=(1, placeholder)):
            with self.assertLogs("cyberguard.app", level="INFO") as logs:
                sender.emit("send_message", {"receiver": "alice_bob", "message": "I will murder you"})
        self.assertNotIn("murder", str(logs.output))
        self.assertEqual([e["name"] for e in sender.get_received()], ["blocked_message_sent", "message_blocked"])
        events = recipient.get_received()
        self.assertEqual([e["name"] for e in events], ["receive_blocked_message"])
        self.assertEqual(events[0]["args"][0]["message"], placeholder["message"])
        self.assertNotIn("murder", str(chat._recent_messages(("sam", "alice_bob"))))

    def test_invalid_detector_results_prevent_delivery(self):
        sender = self.connect("sam")
        self.db.reset_mock()
        for result in ({}, {"blocked": "false"}, {"blocked": False, "action": "BLOCK"}):
            with patch.object(chat, "predict_aggression", return_value=result), self.assertLogs("cyberguard.error"):
                sender.emit("send_message", {"receiver": "alice", "message": "hello"})
            self.assertEqual([e["name"] for e in sender.get_received()], ["error"])
        self.db.assert_not_called()
        self.assertFalse(chat._RECENT_CHAT_BUFFER)

    def test_invalid_payloads_rejected(self):
        client = self.connect("sam")
        for payload in ([1], {"message": 123}, {"receiver": [], "message": "hello"}):
            client.emit("send_message", payload)
            self.assertEqual([e["name"] for e in client.get_received()], ["error"])

    def test_failed_insert_does_not_affect_later_checks(self):
        sender = self.connect("sam")
        with patch.object(chat, "query_db", side_effect=RuntimeError("unavailable")), self.assertLogs("cyberguard.error"):
            sender.emit("send_message", {"receiver": "alice", "message": "hello"})
        self.assertEqual([e["name"] for e in sender.get_received()], ["error"])
        self.assertEqual(chat._recent_messages(("sam", "alice")), [])

    def test_placeholder_failure_rolls_back_violation(self):
        connection = MagicMock()
        connection.cursor.return_value.fetchone.side_effect = [{"violations": 3}, None]
        with patch.object(chat, "get_db", return_value=connection), self.assertRaises(RuntimeError):
            chat.persist_blocked_message("sam", "alice", "test", "AGGRESSIVE", 1, "reason")
        connection.commit.assert_not_called()
        connection.rollback.assert_called_once()
        connection.close.assert_called_once()

    def test_history_is_bounded_scoped_and_expires(self):
        pair = ("sam", "alice")
        with patch.object(chat.time, "monotonic", return_value=100):
            for message in ("first", "second", "third", "fourth"):
                chat._remember_message(pair, message, False)
            self.assertEqual([r["text"] for r in chat._recent_messages(pair)], ["second", "third", "fourth"])
            self.assertEqual(chat._recent_messages(("alice", "sam")), [])
        with patch.object(chat.time, "monotonic", return_value=101 + chat._CONTEXT_TTL_SECONDS):
            self.assertEqual(chat._recent_messages(pair), [])
        with patch.object(chat, "_CONTEXT_MAX_PAIRS", 1):
            chat._remember_message(pair, "one", False)
            chat._remember_message(("sam", "bob"), "two", False)
            self.assertEqual(chat._recent_messages(pair), [])
