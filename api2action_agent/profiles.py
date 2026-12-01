"""Local operator profiles. Keys never appear in list responses."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

FILE = Path.home() / ".config" / "api2action" / "profiles.json"


def load():
    return json.loads(FILE.read_text()) if FILE.exists() else {}


def public():
    return [{k: v for k, v in row.items() if k != "key"} for row in load().values()]


def save(body):
    rows = load()
    ident = body.get("id") or uuid4().hex
    if body.get("id") and ident not in rows:
        raise ValueError("配置已不存在")
    row = {k: str(body.get(k, "")).strip() for k in ("name", "note", "provider", "model", "base", "key")}
    if not row["name"] or not row["model"] or row["provider"] not in {"openai","claude","gemini"}:
        raise ValueError("请填写配置名称、提供商和模型")
    old = rows.get(ident, {})
    if old.get("key") and not row["key"] and any(row[k] != old[k] for k in ("provider", "base")):
        raise ValueError("更改提供商或地址时请重新填写 API Key")
    row["key"] = row["key"] or old.get("key", "")
    rows[ident] = dict(row, id=ident)
    FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=FILE.parent, delete=False) as tmp:
        json.dump(rows, tmp, ensure_ascii=False)
    os.replace(tmp.name, FILE)
    return {"id": ident}


def select(name, *, timeout=None, stream=None, reasoning_effort=None):
    """Resolve a saved profile by ID or unique display name."""
    from .providers import Model

    rows = load()
    row = rows.get(name)
    if row is None:
        matches = [item for item in rows.values() if item["name"] == name]
        if len(matches) != 1:
            raise ValueError("Unknown profile" if not matches else "Ambiguous profile name, use its ID")
        row = matches[0]
    return Model(
        row["provider"],
        row["model"],
        api_key=row["key"],
        base_url=row["base"],
        timeout=timeout,
        stream=stream,
        reasoning_effort=reasoning_effort,
    )


def main():
    import argparse
    from getpass import getpass

    parser = argparse.ArgumentParser(description="Manage local API profiles")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add")
    add.add_argument("name")
    add.add_argument("--provider", choices=["openai", "claude", "gemini"], required=True)
    add.add_argument("--model", required=True)
    add.add_argument("--base", default="")
    commands.add_parser("list")
    args = parser.parse_args()
    if args.command == "list":
        for row in public():
            print(row["id"], row["name"], row["provider"], row["model"], sep="\t")
    else:
        print(save(dict(vars(args), key=getpass("API key (Enter to use environment): ")))["id"])


if __name__ == "__main__":
    main()
