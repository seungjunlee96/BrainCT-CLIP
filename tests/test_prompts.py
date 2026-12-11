"""The zero-shot prompts, pinned verbatim against the published Methods."""

from __future__ import annotations

import pytest

from brainct_clip import prompts


def test_prompt_format_matches_methods():
    text = prompts.build(61, "female", "Critical", "Remarkable")
    assert text.startswith("A non-contrast brain CT scan of a 61-year-old female.")
    assert "\nFindings: " in text
    assert "\nImpression: " in text
    assert text.endswith("Critical acute abnormality.")


def test_three_classes_in_order_with_remarkable_last():
    built = prompts.build_all(61, "male")
    assert len(built) == 3
    assert prompts.CLASSES[-1] == ("Critical", "Remarkable")
    assert built[-1].endswith("Critical acute abnormality.")


def test_published_prompt_is_pinned_verbatim():
    assert prompts.build(61.0, "M", "Benign", "Unremarkable") == (
        "A non-contrast brain CT scan of a 61.0-year-old M.\n"
        "Findings: Chronic changes only. Old hypodense infarct. Stable post-operative "
        "changes. Atrophy and widening of sulci (chronic). Unremarkable study.\n"
        "Impression: Unremarkable study."
    )


def test_unknown_class_is_rejected():
    with pytest.raises(KeyError):
        prompts.build(61, "female", "Mild", "Remarkable")
    with pytest.raises(KeyError):
        prompts.build(61, "female", "Critical", "Unknown")
