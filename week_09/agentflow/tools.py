import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


WIKI_API = "https://en.wikipedia.org/w/api.php"

USER_AGENT = (
    "NEU-INFO7375-AgentFlow/0.1 "
    "(educational replication; "
    "https://github.com/FrayUnderdog/neu-self-improve-ai)"
)

CACHE_DIR = Path("/cache/wiki-search")


def wikipedia_search(query, top_k=3):
    query = query.strip()

    if not query:
        return "Empty search query."

    if not 1 <= top_k <= 5:
        raise ValueError("top_k must be between 1 and 5")

    # Reuse previously retrieved evidence.
    key = hashlib.sha256(
        f"{top_k}:{query}".encode()
    ).hexdigest()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{key}.json"

    if cache_path.exists():
        data = json.loads(cache_path.read_text())
    else:
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 0,
            "gsrlimit": top_k,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exchars": 1500,
            "exlimit": top_k,
            "format": "json",
            "formatversion": 2,
        }

        url = WIKI_API + "?" + urlencode(params)

        request = Request(
            url,
            headers={"User-Agent": USER_AGENT},
        )

        # Bound the request time to avoid idle GPU usage.
        with urlopen(request, timeout=15) as response:
            data = json.load(response)

        if "error" in data:
            raise RuntimeError(str(data["error"]))

        cache_path.write_text(
            json.dumps(data, ensure_ascii=False),
            encoding="utf-8",
        )

        time.sleep(0.5)

    pages = data.get("query", {}).get("pages", [])

    pages = sorted(
        pages,
        key=lambda p: p.get("index", 999),
    )

    documents = []

    for page in pages[:top_k]:
        title = page.get("title", "")
        extract = page.get("extract", "")

        if extract:
            documents.append(
                f"Title: {title}\n{extract}"
            )

    if not documents:
        return "No relevant Wikipedia documents found."

    return "\n\n".join(documents)
