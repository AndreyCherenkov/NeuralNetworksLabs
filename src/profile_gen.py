import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import yaml

from src.core.files import write_yaml

Rule = dict[str, Any]
KindFunction = Callable[[str, Any], Any]
_KINDS: dict[str, KindFunction] = {}
F = TypeVar("F", bound=KindFunction)


def kind(name: str) -> Callable[[F], F]:
    def register(func: F) -> F:
        if name in _KINDS:
            raise ValueError(f"Kind {name!r} already registered")
        _KINDS[name] = func
        return func

    return register


def _slice(h: str, rule: Rule) -> str:
    a, b = rule["slice"]
    return h[a:b]


@kind("prefix")
def _prefix(h: str, rule: Rule) -> str:
    return rule["prefix"] + _slice(h, rule)


@kind("hash")
def _hash(h: str, rule: Rule) -> str:
    return h


@kind("mod_number")
def _mod(h: str, rule: Rule) -> int:
    return int(_slice(h, rule), 16) % rule["mod"]


@kind("choice")
def _choice(h: str, rule: Rule) -> Any:
    choices = rule["choices"]
    return choices[int(_slice(h, rule), 16) % len(choices)]


def _load_specs(spec_path: Path) -> dict:
    data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    fields = set()
    for rule in data["fields"]:
        if rule["kind"] not in _KINDS:
            raise ValueError(f"Unknown kind {rule['kind']}")
        if rule["field"] in fields:
            raise ValueError(f"Duplicate field {rule['field']}")
        fields.add(rule["field"])
    return data


SPEC = Path("configs/profile_specs.yml")
DEFAULT_PROFILE = Path("configs/profiles/current.yaml")


def from_hash(student_hash: str, specs: Path = SPEC) -> dict:
    if len(student_hash) != 64 or any(ch not in "0123456789abcdef" for ch in student_hash):
        raise ValueError("Invalid SHA-256")
    profile = {}
    for rule in _load_specs(specs)["fields"]:
        section, field = rule["field"].split(".")
        profile.setdefault(section, {})[field] = _KINDS[rule["kind"]](student_hash, rule)
    return profile


def generate_profile(student_id: str) -> dict:
    normalized = "".join(student_id.split())
    if not normalized:
        raise ValueError("Empty student ID")
    return from_hash(hashlib.sha256(normalized.encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description="Generate an anonymous profile")
    parser.add_argument("--student-id", "--id", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_PROFILE)
    args = parser.parse_args()
    profile = generate_profile(args.student_id)
    write_yaml(args.out, profile)
    print(profile["profile"]["id"], args.out)


if __name__ == "__main__":
    main()
