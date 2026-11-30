"""
KataRank — Lightweight SGF move extractor
==========================================
Parses the main-line move sequence from an SGF string into the format
required by KataGo's analysis JSON protocol.

Only handles the main trunk of the game tree (no branches). Sufficient
for reviewed human games — variations/branches are not needed here.
"""

import re
from typing import Dict, List, Optional

# GTP column letters — skips 'I' as per GTP standard
_GTP_COLS = 'ABCDEFGHJKLMNOPQRST'


def _sgf_to_gtp(sgf_coord: str, board_size: int = 19) -> Optional[str]:
    """Convert SGF coordinate (e.g. 'pd') to GTP notation (e.g. 'Q16').

    Returns 'pass' for empty-string coords (SGF pass) or 'tt' (old-style pass).
    Returns None for invalid coords.
    """
    if not sgf_coord or sgf_coord == 'tt':
        return 'pass'
    if len(sgf_coord) != 2:
        return None
    col_idx = ord(sgf_coord[0]) - ord('a')
    row_from_top = ord(sgf_coord[1]) - ord('a')
    if not (0 <= col_idx < board_size and 0 <= row_from_top < board_size):
        return None
    gtp_row = board_size - row_from_top
    return f'{_GTP_COLS[col_idx]}{gtp_row}'


# Setup-stone properties (AB/AW) with all their values. The lookbehind keeps
# e.g. a hypothetical 'XAB' from matching; values hold coords only, so a
# plain [^\]] is enough here.
_SETUP_RE = re.compile(r'(?<![A-Za-z])(AB|AW)((?:\s*\[[^\]]*\])+)')
_VALUE_RE = re.compile(r'\[([^\]]*)\]')
_FIRST_MOVE_RE = re.compile(r';\s*[BW]\[')


def _expand_point_list(value: str, board_size: int) -> List[str]:
    """One AB/AW value → GTP points. Handles FF[4] compressed rectangles
    ('aa:cc' = every point from a1-corner to c3-corner)."""
    if ':' in value:
        a, b = value.split(':', 1)
        if len(a) != 2 or len(b) != 2:
            return []
        c0, c1 = sorted((ord(a[0]), ord(b[0])))
        r0, r1 = sorted((ord(a[1]), ord(b[1])))
        coords = [chr(c) + chr(r) for c in range(c0, c1 + 1) for r in range(r0, r1 + 1)]
    else:
        coords = [value]
    out = []
    for c in coords:
        gtp = _sgf_to_gtp(c, board_size)
        if gtp is not None and gtp != 'pass':
            out.append(gtp)
    return out


def extract_initial_stones(sgf: str, board_size: int = 19) -> List[List[str]]:
    """Setup stones (AB/AW) placed before the first move — handicap stones
    and any other set-up position — as [[color, gtp], ...] for KataGo's
    'initialStones'. Setup properties after the first move are ignored
    (the move list can't express them)."""
    first = _FIRST_MOVE_RE.search(sgf)
    head = sgf[:first.start()] if first else sgf
    stones: List[List[str]] = []
    seen = set()
    for m in _SETUP_RE.finditer(head):
        color = 'B' if m.group(1) == 'AB' else 'W'
        for v in _VALUE_RE.findall(m.group(2)):
            for gtp in _expand_point_list(v.strip(), board_size):
                if gtp not in seen:
                    seen.add(gtp)
                    stones.append([color, gtp])
    return stones


_MOVE_NUMBER_RE = re.compile(r';\s*([BW])\[([a-t]{0,2})\]')


def move_numbers_by_color(sgf: str) -> Dict[str, List[int]]:
    """1-based SGF move numbers of each side's non-pass moves, in order.

    batch_analysis emits one record per evaluated (non-pass) move, split by
    color; the i-th Black record belongs to move ``out['B'][i]``. Passes
    count toward the numbering (GOPredict numbers moves the same way) but
    get no entry. Handles White-first (handicap) games, which a strict
    B/W alternation would shift by one.
    """
    out: Dict[str, List[int]] = {'B': [], 'W': []}
    for n, m in enumerate(_MOVE_NUMBER_RE.finditer(sgf), start=1):
        if m.group(2) not in ('', 'tt'):
            out[m.group(1)].append(n)
    return out


def extract_moves_for_analysis(sgf: str) -> Optional[Dict]:
    """Parse an SGF string and return a dict ready for the KataGo analysis JSON protocol.

    Returns None if no moves are found.

    Returned dict keys:
        initial_stones — Setup stones (handicap etc.), [[color, gtp_coord], ...]
        moves      — List of [color, gtp_coord] pairs, e.g. [['B','Q16'],['W','D4'],...]
        board_size  — int (default 19)
        komi        — float (default 6.5)
        rules       — str ('chinese' | 'japanese' | 'korean' | 'aga'), default 'chinese'
    """
    # Board size
    sz_m = re.search(r'SZ\[(\d+)\]', sgf)
    board_size = int(sz_m.group(1)) if sz_m else 19

    # Komi
    km_m = re.search(r'KM\[([\d.]+)\]', sgf)
    komi = float(km_m.group(1)) if km_m else 6.5

    # Rules — normalise to KataGo form
    ru_m = re.search(r'RU\[([^\]]+)\]', sgf, re.IGNORECASE)
    raw = ru_m.group(1).lower() if ru_m else ''
    if 'chinese' in raw:
        rules = 'chinese'
    elif 'japanese' in raw:
        rules = 'japanese'
    elif 'korean' in raw:
        rules = 'korean'
    elif 'aga' in raw:
        rules = 'aga'
    else:
        rules = 'chinese'

    # Main-line move sequence: find B[..] and W[..] in SGF order.
    # This regex captures the color and the coordinate (0-2 lowercase letters).
    moves: List[List[str]] = []
    for m in re.finditer(r';([BW])\[([a-s]{0,2})\]', sgf):
        color = m.group(1)
        coord = m.group(2)
        gtp = _sgf_to_gtp(coord, board_size)
        if gtp is not None:
            moves.append([color, gtp])

    if not moves:
        return None

    return {
        'initial_stones': extract_initial_stones(sgf, board_size),
        'moves': moves,
        'board_size': board_size,
        'komi': komi,
        'rules': rules,
    }
