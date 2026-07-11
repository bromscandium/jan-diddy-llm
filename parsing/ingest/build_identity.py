import collections
import json
import re
from pathlib import Path

import ijson
from tqdm import tqdm

from shared.configs import dataset as settings
from shared.configs import persona
from shared.logger import logger

_NORM = re.compile(r"[\W_]+")
_OUT = Path(__file__).resolve().parents[2] / "shared" / "identity.json"


def _norm(s: str) -> str:
    return _NORM.sub("", (s or "").lower())


def _scan(result_json: Path, id_display, aliases, handles) -> None:
    with open(result_json, "rb") as f:
        for msg in tqdm(ijson.items(f, "messages.item"), unit=" msg"):
            fid = msg.get("from_id")
            frm = msg.get("from")
            if isinstance(fid, str) and fid.startswith("user") and fid[4:].isdigit() and frm:
                uid = int(fid[4:])
                id_display[uid][str(frm)] += 1
                aliases[uid].add(_norm(str(frm)))
            text = msg.get("text")
            if not isinstance(text, list):
                continue
            for part in text:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "mention":
                    handle = str(part.get("text", "")).lstrip("@")
                    if handle:
                        handles.add(handle)
                elif ptype in ("mention_name", "text_mention"):
                    uid2 = part.get("user_id")
                    txt = part.get("text")
                    if uid2 is not None and txt and str(uid2).isdigit():
                        aliases[int(uid2)].add(_norm(str(txt)))


def build() -> None:
    dirty = settings.dirty_dir
    exports = [d / "result.json" for d in sorted(dirty.iterdir()) if d.is_dir()] if dirty.exists() else []
    exports = [p for p in exports if p.exists()]
    if not exports:
        logger.warning(f"no exports under {dirty}")
        return

    id_display: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    aliases: dict[int, set[str]] = collections.defaultdict(set)
    handles: set[str] = set()
    for result_json in exports:
        logger.info(f"scanning {result_json}")
        _scan(result_json, id_display, aliases, handles)

    norm_to_ids: dict[str, set[int]] = collections.defaultdict(set)
    for uid, names in aliases.items():
        for nm in names:
            if nm:
                norm_to_ids[nm].add(uid)

    handle_to_id: dict[str, int] = {}
    for handle in handles:
        ids = norm_to_ids.get(_norm(handle))
        if ids and len(ids) == 1:
            handle_to_id[handle.lower()] = next(iter(ids))

    if persona.PERSONA_SPEAKER_ID.startswith("user") and persona.PERSONA_DISPLAY:
        handle_to_id.setdefault(persona.PERSONA_DISPLAY.lower(), int(persona.PERSONA_SPEAKER_ID[4:]))

    id_to_display = {str(uid): c.most_common(1)[0][0] for uid, c in id_display.items()}
    out = {"handle_to_id": handle_to_id, "id_to_display": id_to_display}
    _OUT.write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    logger.info(f"wrote {_OUT}: {len(handle_to_id)}/{len(handles)} handles resolved, {len(id_to_display)} users")


if __name__ == "__main__":
    build()
