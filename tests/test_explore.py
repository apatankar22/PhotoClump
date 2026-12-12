import numpy as np

from photo_sim_sort.explore import diverse_shortlist, match_questions


def test_shortlist_covers_all_photos_without_repeat_selections():
    vectors = np.array([[1, 0], [1, 0], [0, 1], [-1, 0], [-1, 0]])
    shortlist = diverse_shortlist(vectors)

    assert len(shortlist) == 3
    assert sorted(count for _, count in shortlist) == [1, 2, 2]
    assert diverse_shortlist(np.zeros((2, 2))) == [(0, 1), (1, 1)]


def test_match_game_rejects_near_duplicate_distractors():
    vectors = np.array([[1, 0], [1, 0], [1, 0], [0.6, 0.8], [0, 1]])

    assert match_questions(vectors, [(0, 1)]) == [(0, [1, 3, 4], 1)]
    assert not match_questions(vectors[:4], [(0, 1)])
