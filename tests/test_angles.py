import numpy as np
import pytest

from photo_sim_sort.angles import SAMPLE_RATE, audio_offset


@pytest.mark.parametrize("offset", [0.35, -0.25])
def test_audio_offset_recovers_capture_start(offset):
    audio = np.random.default_rng(1).normal(size=5 * SAMPLE_RATE)
    first_start = SAMPLE_RATE
    second_start = first_start + round(offset * SAMPLE_RATE)
    reference = audio[first_start:first_start + 3 * SAMPLE_RATE]
    angle = audio[second_start:second_start + 3 * SAMPLE_RATE] * 0.6 + 0.02

    assert audio_offset(reference, angle, 1) == pytest.approx(offset)


def test_audio_offset_rejects_silence():
    audio = np.zeros(2 * SAMPLE_RATE)
    with pytest.raises(ValueError, match="No clear shared audio match"):
        audio_offset(audio, audio, 1)
