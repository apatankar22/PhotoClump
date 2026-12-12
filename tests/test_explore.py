import numpy as np

from photo_sim_sort.explore import diverse_shortlist


def test_shortlist_covers_all_photos_without_repeat_selections():
    vectors = np.array([[1, 0], [1, 0], [0, 1], [-1, 0], [-1, 0]])
    shortlist = diverse_shortlist(vectors)

    assert len(shortlist) == 3
    assert sorted(count for _, count in shortlist) == [1, 2, 2]
    assert diverse_shortlist(np.zeros((2, 2))) == [(0, 1), (1, 1)]
