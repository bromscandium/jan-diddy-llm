LINK_ENTITY_TYPES = {"link", "text_link"}


def flatten_text(text: object) -> str:
    if text is None:
        return ""
    if isinstance(text, str):
        return text
    if isinstance(text, list):
        parts: list[str] = []
        for item in text:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(text)


def has_link_entity(text: object) -> bool:
    if isinstance(text, list):
        return any(isinstance(i, dict) and i.get("type") in LINK_ENTITY_TYPES for i in text)
    return False
