import asyncio
import os

import asyncpg
import httpx
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DOSSIER_MODEL = os.environ.get("DOSSIER_MODEL", "llama3.1:8b")
MIN_MESSAGES = int(os.environ.get("DOSSIER_MIN_MESSAGES", "100"))
RECENT = int(os.environ.get("DOSSIER_RECENT", "60"))
MAX_USERS = int(os.environ.get("DOSSIER_MAX_USERS", "50"))
MAX_LEN = int(os.environ.get("DOSSIER_MAX_LEN", "220"))

_USERS = """
    SELECT user_id, max(username) AS username, count(*) AS n
    FROM llm.messages WHERE user_id IS NOT NULL AND text <> ''
    GROUP BY user_id HAVING count(*) >= $1
    ORDER BY n DESC LIMIT $2
"""
_MSGS = "SELECT text FROM llm.messages WHERE user_id = $1 AND text <> '' ORDER BY id DESC LIMIT $2"

_SYSTEM = (
    "Ти описуєш учасника неформального студентського чату для іншого учасника. "
    "На основі його повідомлень дай 1-2 короткі рядки: манера спілкування, характерні приколи/теми, роль у чаті. "
    "Живою мовою, без вступів і без лапок. Якщо даних мало — коротко як є."
)


async def _summarize(client: httpx.AsyncClient, name: str, msgs: list[str]) -> str | None:
    joined = "\n".join(msgs)
    try:
        resp = await client.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": DOSSIER_MODEL,
                "messages": [
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": f"Учасник {name}. Його повідомлення:\n{joined}"},
                ],
                "stream": False,
                "options": {"temperature": 0.3},
            },
        )
        resp.raise_for_status()
        text = resp.json().get("message", {}).get("content", "").strip()
        return text[:MAX_LEN] or None
    except Exception:
        return None


async def main() -> None:
    url = os.environ["DATABASE_URL"]
    conn = await asyncpg.connect(url)
    users = await conn.fetch(_USERS, MIN_MESSAGES, MAX_USERS)
    done = 0
    async with httpx.AsyncClient(timeout=120.0) as client:
        for u in users:
            rows = await conn.fetch(_MSGS, u["user_id"], RECENT)
            notes = await _summarize(client, u["username"] or "?", [r["text"] for r in rows])
            if not notes:
                continue
            res = await conn.execute("UPDATE llm.user_profiles SET notes=$2 WHERE user_id=$1", u["user_id"], notes)
            if res.endswith("0"):
                await conn.execute(
                    "INSERT INTO llm.user_profiles (user_id, username, notes, created_at) VALUES ($1,$2,$3, now())",
                    u["user_id"], u["username"], notes,
                )
            done += 1
            print(f"{u['username']} ({u['n']} msgs): {notes[:80]}")
    await conn.close()
    print(f"wrote dossiers for {done}/{len(users)} users")


if __name__ == "__main__":
    asyncio.run(main())
