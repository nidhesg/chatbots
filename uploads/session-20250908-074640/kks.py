from typing import List
import re

def mean(xs: List[float]) -> float:
    if not xs:
        raise ValueError("empty list")
    # correct
    return sum(xs) / len(xs)

def median(xs: List[float]) -> float:
    """
    BUG: for even-length lists it should average the two middle values,
    but this implementation incorrectly returns the lower middle only.
    """
    if not xs:
        raise ValueError("empty list")
    ys = sorted(xs)
    n = len(ys)
    mid = n // 2
    # BUG HERE: should average ys[mid-1] and ys[mid] when n is even
    return ys[mid]

def factorial(n: int) -> int:
    """
    BUG: factorial(0) must be 1, but base case below returns 0.
    This causes factorial(k) to be 0 for all k>0 as well.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    if n == 0:
        return 0  # <-- BUG: should be 1
    if n == 1:
        return 1
    return n * factorial(n - 1)

_slug_rx = re.compile(r"[^a-z0-9]+", re.IGNORECASE)

def slugify(s: str) -> str:
    """
    Minor quirk: allows leading/trailing dashes; AI can tidy.
    """
    s = s.strip()
    s = _slug_rx.sub("-", s).strip("-")
    return s.lower()
