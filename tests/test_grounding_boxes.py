import pytest

from robopolicy.grounding_boxes import decode_single_box


@pytest.mark.parametrize("answer", ["[100,200,300,400]", "```json\n[[100,200,300,400]]\n```"])
def test_accept_one_box_from_grounding_model(answer):
    assert decode_single_box(answer, (200, 300, 3)) == [30., 40., 90., 80.]


@pytest.mark.parametrize("answer", ["[]", "[[0,0,40,40],[20,20,80,80]]", "[0,0,9,9]",
                                     "[0,0,40,1200]", "[40,40,20,20]", "not a box"])
def test_abstain_from_ambiguous_or_invalid_grounding(answer):
    assert decode_single_box(answer, (200, 300, 3)) is None
