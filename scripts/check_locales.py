#!/usr/bin/env python3
"""Check locales/*.json against the strings the app actually translates.

Translatable strings are the literal arguments of:
  * _("...") in modules/ui.py
  * make(field, "label", "tooltip") option switches in modules/ui.py
  * update_status("...") / set_status("...") anywhere under modules/
    (status text is passed through _() by modules.ui.update_status)

f-strings are skipped: they can't be looked up in a translation table.

Usage:
  python scripts/check_locales.py          # report; exit 1 if a locale has missing or stale keys
  python scripts/check_locales.py --fix    # drop stale keys, add missing keys with the
                                           # English text as value (= untranslated)

A value equal to its key counts as untranslated.
"""
import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCALES = ROOT / "locales"
STATUS_FUNCS = {"update_status", "set_status"}


def _literal(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _call_name(call: ast.Call):
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def collect_strings() -> set[str]:
    strings: set[str] = set()
    for path in (ROOT / "modules").rglob("*.py"):
        is_ui = path.name == "ui.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            args: list = []
            if name in STATUS_FUNCS or (is_ui and name == "_"):
                args = node.args[:1]
            elif is_ui and name == "make":
                args = node.args[1:3]
            for arg in args:
                text = _literal(arg)
                if text:
                    strings.add(text)
    return strings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fix", action="store_true", help="rewrite locale files")
    args = parser.parse_args()

    strings = collect_strings()
    print(f"{len(strings)} translatable strings in modules/")
    out_of_sync = False
    for path in sorted(LOCALES.glob("*.json")):
        data: dict = json.loads(path.read_text(encoding="utf-8"))
        stale = sorted(set(data) - strings)
        missing = sorted(strings - set(data))
        translated = sum(1 for k in strings if k in data and data[k] != k)
        print(f"  {path.name:11} translated {translated:3}/{len(strings)}  "
              f"missing {len(missing):3}  stale {len(stale):3}")
        out_of_sync = out_of_sync or bool(stale or missing)
        if args.fix:
            fixed = {k: data.get(k, k) for k in sorted(strings)}
            path.write_text(json.dumps(fixed, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
    if args.fix:
        print("Locale files rewritten. Untranslated entries have value == key.")
        return 0
    return 1 if out_of_sync else 0


if __name__ == "__main__":
    sys.exit(main())
