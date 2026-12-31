"""Prompt injection check and Redis semantic cache."""
import json, logging, re
import numpy as np
from backend.app.core.config import settings

INJECTION = re.compile(r"(ignore|disregard|forget) .{0,30}(instructions|rules)|system prompt|developer mode", re.I)

def is_injection(text: str) -> bool:
    return bool(INJECTION.search(text))

class SemanticCache:
    def __init__(self):
        import redis
        self.db = redis.from_url(settings.redis_url, socket_timeout=1, socket_connect_timeout=1)

    def get(self, key: str, vector):
        try:
            for raw in self.db.lrange(key, 0, 199):
                item = json.loads(raw)
                if float(np.dot(vector, item["v"])) >= 0.95:
                    return item["a"]
        except Exception as exc:
            logging.warning("cache unavailable: %s", type(exc).__name__)

    def put(self, key: str, vector, answer: dict):
        try:
            self.db.lpush(key, json.dumps({"v": [float(x) for x in vector], "a": answer}))
            self.db.ltrim(key, 0, 199)
            self.db.expire(key, 3600)
        except Exception as exc:
            logging.warning("cache unavailable: %s", type(exc).__name__)
