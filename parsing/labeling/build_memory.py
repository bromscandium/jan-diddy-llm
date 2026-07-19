import asyncio
import sys
from datetime import date

from engine.services import memory

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(memory.refresh(date.fromisoformat(arg) if arg else None))
