"""extract_moves_for_analysis / extract_initial_stones — setup stones reach
KataGo's analysis JSON 'initialStones' instead of being dropped."""

from katarank._sgf_parse import extract_initial_stones, extract_moves_for_analysis


def test_handicap_stones_become_initial_stones():
    sgf = '(;GM[1]FF[4]SZ[19]HA[3]KM[0.5]AB[dd][pp][dp];W[qc];B[qd])'
    p = extract_moves_for_analysis(sgf)
    assert p['initial_stones'] == [['B', 'D16'], ['B', 'Q4'], ['B', 'D4']]
    assert p['moves'] == [['W', 'R17'], ['B', 'R16']]
    assert p['komi'] == 0.5


def test_even_game_has_no_initial_stones():
    p = extract_moves_for_analysis('(;GM[1]SZ[19]KM[7.5];B[pd];W[dp])')
    assert p['initial_stones'] == []


def test_ab_and_aw_with_whitespace_between_values():
    sgf = '(;SZ[19]AB[aa] [bb]\n[cc]AW[ss];B[dd])'
    assert extract_initial_stones(sgf, 19) == [
        ['B', 'A19'], ['B', 'B18'], ['B', 'C17'], ['W', 'T1'],
    ]


def test_compressed_rectangle_is_expanded():
    assert extract_initial_stones('(;SZ[9]AB[aa:bb];W[ee])', 9) == [
        ['B', 'A9'], ['B', 'A8'], ['B', 'B9'], ['B', 'B8'],
    ]


def test_setup_after_first_move_is_ignored():
    # Mid-game AB (an edited position) can't be expressed as initialStones.
    sgf = '(;SZ[19];B[pd];W[dp]AB[aa];B[qq])'
    assert extract_initial_stones(sgf, 19) == []


def test_player_name_property_is_not_setup():
    # 'PB[...]' / 'AB' lookbehind: names never leak in as stones.
    sgf = '(;SZ[19]PB[AB]PW[x]AB[dd];W[pp])'
    assert extract_initial_stones(sgf, 19) == [['B', 'D16']]
