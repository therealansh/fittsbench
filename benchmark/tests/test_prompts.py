import pandas as pd
import pytest

from fittsbench import prompts
from fittsbench.loaders import mackenzie, pdd


@pytest.fixture(scope="module")
def mack():
    return mackenzie.load_conditions()


@pytest.fixture(scope="module")
def pointing():
    return pdd.load_conditions()


def _empty(frame):
    return frame.iloc[0:0]


def test_pdd_prompts_carry_physical_millimetres(pointing):
    text = prompts.render(dataset="pdd", task="time", conditions=pointing,
                          anchors=_empty(pointing), version="v1")
    assert "mm" in text
    assert "212 mm" in text and "70.6 mm" in text
    # Pixels are kept in the record for provenance but are not the geometry
    # the model is asked to reason about.
    assert "765 pixels" not in text


def test_pdd_prompts_state_the_device_and_the_instruction(pointing):
    text = prompts.render(dataset="pdd", task="time", conditions=pointing,
                          anchors=_empty(pointing), version="v1")
    assert "gain 4.36" in text
    assert "error rate below 5%" in text


def test_mackenzie_prompts_use_pixels_because_no_physical_size_is_recoverable(mack):
    # The table is in experimental units of 8 pixels and the paper gives no
    # display geometry, so millimetres would be an invention.
    text = prompts.render(dataset="mackenzie", task="time", conditions=mack,
                          anchors=_empty(mack), version="v1")
    assert "pixels" in text
    assert "mm" not in text


def test_zero_anchor_prompt_leaks_no_measured_value(mack):
    text = prompts.render(dataset="mackenzie", task="time", conditions=mack,
                          anchors=_empty(mack), version="v1")
    for value in mack["time_ms"]:
        assert str(int(value)) not in text


def test_anchor_prompt_shows_only_the_anchor_values(mack):
    anchors = mack[mack["cond_id"].isin(["A8W8", "A64W1"])]
    scored = mack[~mack["cond_id"].isin(["A8W8", "A64W1"])]
    text = prompts.render(dataset="mackenzie", task="time", conditions=scored,
                          anchors=anchors, version="v1")
    assert "254" in text and "1137" in text          # the two anchors
    for value in scored["time_ms"]:
        assert str(int(value)) not in text            # nothing else


def test_prompt_asks_for_ids_so_replies_can_be_matched(mack):
    text = prompts.render(dataset="mackenzie", task="time", conditions=mack,
                          anchors=_empty(mack), version="v1")
    assert '"cond_id"' in text
    assert "exactly 16 entries" in text
    assert "no code fences" in text.lower() or "without code fences" in text.lower()


def test_error_task_asks_for_a_percentage(mack):
    text = prompts.render(dataset="mackenzie", task="error", conditions=mack,
                          anchors=_empty(mack), version="v1")
    assert "error rate as a percentage" in text
    assert "error_pct" in text


def test_error_anchors_are_shown_as_percentages(mack):
    anchors = mack[mack["cond_id"] == "A64W1"]           # 9.9% observed
    text = prompts.render(dataset="mackenzie", task="error", conditions=mack,
                          anchors=anchors, version="v1")
    assert "9.9 percent" in text


def test_the_two_versions_differ_in_wording_but_ask_the_same_thing(mack):
    a = prompts.render(dataset="mackenzie", task="time", conditions=mack,
                       anchors=_empty(mack), version="v1")
    b = prompts.render(dataset="mackenzie", task="time", conditions=mack,
                       anchors=_empty(mack), version="v2")
    assert a != b
    for text in (a, b):
        assert '"predictions"' in text and "exactly 16 entries" in text


def test_no_prompt_names_fitts_law_or_the_index_of_difficulty(mack, pointing):
    # Naming the model would hand over the answer's structure.
    for dataset, frame in (("mackenzie", mack), ("pdd", pointing)):
        for version in prompts.PROMPT_VERSIONS:
            text = prompts.render(dataset=dataset, task="time", conditions=frame,
                                  anchors=_empty(frame), version=version).lower()
            assert "fitts" not in text
            assert "index of difficulty" not in text


def test_unknown_task_version_or_dataset_is_rejected(mack):
    with pytest.raises(ValueError, match="task"):
        prompts.render(dataset="mackenzie", task="throughput", conditions=mack,
                       anchors=_empty(mack), version="v1")
    with pytest.raises(ValueError, match="version"):
        prompts.render(dataset="mackenzie", task="time", conditions=mack,
                       anchors=_empty(mack), version="v9")
    with pytest.raises(ValueError, match="dataset"):
        prompts.render(dataset="henze", task="time", conditions=mack,
                       anchors=_empty(mack), version="v1")
