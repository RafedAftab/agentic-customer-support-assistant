def format_sources(docs: list[dict]) -> str:
    sources = []
    seen = set()

    for doc in docs:
        source = doc.get("source", "unknown")
        if source in seen:
            continue
        seen.add(source)
        sources.append(f"- {source}")

    if not sources:
        return "Sources: none"

    return "Sources:\n" + "\n".join(sources)


def unique_sources(docs: list[dict]) -> list[str]:
    seen = set()
    sources = []
    for doc in docs:
        source = doc.get("source", "unknown")
        if source not in seen:
            seen.add(source)
            sources.append(source)
    return sources
