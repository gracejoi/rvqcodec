import rvqcodec


def test_version_is_a_string() -> None:
    assert isinstance(rvqcodec.__version__, str)
    assert rvqcodec.__version__.count(".") >= 2
