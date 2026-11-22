import pytest

from poc.sequence import match_schedule


@pytest.mark.parametrize("final", [17, 18, 27])
def test_faceoff_schedule_preserves_cp17_and_anchors_the_final_checkpoint(final):
    matches = match_schedule(final)
    pairs = [(m["variant"], m["control"]) for m in matches]
    assert pairs[:3] == [("cp17", "cp15"), ("cp17", "cp16"), ("cp17", "old29")]
    assert len(set(pairs)) == len(pairs)
    assert all(a != b for a, b in pairs)
    assert (f"cp{final}", "cp15") in pairs
    assert (f"cp{final}", f"cp{final - 1}") in pairs
    assert (f"cp{final}", "old29") in pairs
    if final == 27:
        assert len(pairs) == 13
        assert ("cp21", "cp17") in pairs
        assert ("cp25", "cp21") in pairs
        assert ("cp27", "cp25") in pairs
