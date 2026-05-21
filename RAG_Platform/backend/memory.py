import os
import sqlite3
import threading
from functools import lru_cache
from typing import List
from langchain.schema import HumanMessage, AIMessage, BaseMessage
# from backend.config import get_settings
from config import get_settings

class ConversationMemoryManager:
    def __init__(self):
        self.settings = get_settings()
        os.makedirs(os.path.dirname(self.settings.MEMORY_DB_PATH), exist_ok=True)
        self.db_path = self.settings.MEMORY_DB_PATH
        self._local = threading.local()
        self._init_db()

    def _get_conn(self):
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        return self._local.conn

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_session ON messages(session_id)")
        conn.commit()
        conn.close()

    def add_message(self, session_id: str, role: str, content: str):
        conn = self._get_conn()
        conn.execute(
            "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, content),
        )
        conn.commit()

    def add_human_message(self, session_id: str, content: str):
        self.add_message(session_id, "human", content)

    def add_ai_message(self, session_id: str, content: str):
        self.add_message(session_id, "ai", content)

    def get_messages(self, session_id: str) -> List[BaseMessage]:
        conn = self._get_conn()
        cur = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        )
        rows = cur.fetchall()
        messages = []
        for role, content in rows:
            if role == "human":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))
        return messages

    def clear(self, session_id: str):
        conn = self._get_conn()
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.commit()

@lru_cache()
def get_memory_manager():
    return ConversationMemoryManager()