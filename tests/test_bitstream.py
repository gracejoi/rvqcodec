import numpy as np

from rvqcodec.bitstream.reader import BitReader, unpack_array
from rvqcodec.bitstream.writer import BitWriter, pack_array


def test_single_values_round_trip() -> None:
    writer = BitWriter()
    values = [(5, 3), (1023, 10), (0, 1), (255, 8)]
    for v, w in values:
        writer.write(v, w)
    reader = BitReader(writer.getvalue())
    for v, w in values:
        assert reader.read(w) == v


def test_array_round_trip_for_all_widths() -> None:
    rng = np.random.default_rng(0)
    for width in (1, 4, 8, 10, 12):
        arr = rng.integers(0, 1 << width, size=257)
        packed = pack_array(arr, width)
        out = unpack_array(packed, arr.shape[0], width)
        assert np.array_equal(arr, out)


def test_packing_is_tight() -> None:
    arr = np.zeros(64, dtype=np.int64)  # 64 codes * 10 bits = 640 bits = 80 bytes
    assert len(pack_array(arr, 10)) == 80


def test_out_of_range_rejected() -> None:
    writer = BitWriter()
    try:
        writer.write(16, 4)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
