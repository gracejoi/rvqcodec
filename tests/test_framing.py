import numpy as np

from rvqcodec.dsp.framing import frame_signal, overlap_add


def test_frame_signal_shapes_and_content() -> None:
    x = np.arange(10, dtype=np.float64)
    frames = frame_signal(x, frame_length=4, hop=2)
    assert frames.shape == (4, 4)
    assert np.array_equal(frames[0], [0, 1, 2, 3])
    assert np.array_equal(frames[1], [2, 3, 4, 5])


def test_frame_signal_pads_short_input() -> None:
    frames = frame_signal(np.ones(3), frame_length=8, hop=4)
    assert frames.shape == (1, 8)
    assert frames[0, 3:].sum() == 0.0


def test_overlap_add_inverts_non_overlapping_frames() -> None:
    x = np.arange(12, dtype=np.float64)
    frames = frame_signal(x, frame_length=4, hop=4)
    assert np.array_equal(overlap_add(frames, hop=4), x)
