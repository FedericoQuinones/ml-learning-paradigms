"""Shared utilities for formatting results."""

SEPARATOR = "=" * 60
SUBSEP = "-" * 40


def print_header(title: str, learning_type: str):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(f"  Learning type: {learning_type}")
    print(SEPARATOR)


def print_section(title: str):
    print(f"\n  {SUBSEP}")
    print(f"  {title}")
    print(f"  {SUBSEP}")


def print_metric(name: str, value, indent=4):
    spaces = " " * indent
    if isinstance(value, float):
        print(f"{spaces}{name}: {value:.4f}")
    else:
        print(f"{spaces}{name}: {value}")
