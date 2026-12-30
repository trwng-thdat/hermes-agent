"""Link digest of a folder of markdown pages.

A caller that draws the pages as a graph needs each page's type, title and
outgoing ``[[wikilinks]]``, not its text. Reading them here, next to the disk,
replaces one file request per page with a single response.
"""

import os
import re
import stat
import time
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional

MAX_PAGE_BYTES = 1024 * 1024
WALK_BUDGET_SECONDS = 20.0

_FRONTMATTER_RE = re.compile(r"---\r?\n([\s\S]*?)\r?\n---")
# Target and alias are capped: unbounded, a page of unclosed "[[" or "[[a|" is
# rescanned from every opener, and the regex holds the GIL for the whole of that
# quadratic scan.
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]{1,300}?)(?:\|[^\]]{0,300})?\]\]")
_QUOTE_RE = re.compile(r"^[\"']|[\"']$")


def _frontmatter_field(block: str, key: str) -> Optional[str]:
    match = re.search(rf"^{key}:\s*(.+)$", block, re.MULTILINE)
    return _QUOTE_RE.sub("", match.group(1).strip()) if match else None


def page_links(text: str) -> Dict[str, Any]:
    frontmatter = _FRONTMATTER_RE.match(text)
    block = frontmatter.group(1) if frontmatter else ""
    targets = (target.strip() for target in _WIKILINK_RE.findall(text))
    return {
        "type": _frontmatter_field(block, "type"),
        "title": _frontmatter_field(block, "title"),
        "links": list(dict.fromkeys(target for target in targets if target)),
    }


def collect_markdown_links(
    root: Path,
    *,
    exclude_dirs: FrozenSet[str],
    allowed: Callable[[Path], bool],
    budget_seconds: float = WALK_BUDGET_SECONDS,
) -> Dict[str, Any]:
    """Pages under ``root``. ``unreadable`` counts what was left out: a file or
    folder that could not be read, and one more when the time budget ran out."""
    pages: List[Dict[str, Any]] = []
    unreadable = 0
    deadline = time.monotonic() + budget_seconds

    def unlisted(_error: OSError) -> None:
        nonlocal unreadable
        unreadable += 1

    out_of_time = False
    for current, dirs, files in os.walk(root, onerror=unlisted):
        if out_of_time:
            break
        folder = Path(current)
        dirs[:] = sorted(name for name in dirs if name not in exclude_dirs and allowed(folder / name))
        for name in sorted(files):
            if time.monotonic() > deadline:
                out_of_time = True
                unreadable += 1
                break
            if not name.lower().endswith(".md"):
                continue
            target = folder / name
            if not allowed(target):
                continue
            try:
                path = str(target)
                path.encode("utf-8")
                found = target.stat()
                if not stat.S_ISREG(found.st_mode) or found.st_size > MAX_PAGE_BYTES:
                    unreadable += 1
                    continue
                text = target.read_bytes().decode("utf-8", errors="replace")
            except FileNotFoundError:
                continue
            except (OSError, UnicodeEncodeError):
                unreadable += 1
                continue
            pages.append({"path": path, **page_links(text)})
    return {"pages": pages, "unreadable": unreadable}
