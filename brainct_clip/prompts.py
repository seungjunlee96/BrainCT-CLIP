"""The zero-shot prompts, verbatim as the Methods reports them.

Methods: "We constructed natural language prompts incorporating patient
demographics (age, sex) and clinical class descriptions, adapting the standard
radiology report format: 'A non-contrast brain CT scan of a {age}-year-old
{sex}. Findings: {description}. Impression: {impression}.'"

The wording is part of the method: a zero-shot result is a property of the
prompt as much as of the model, so these strings are kept in one place and are
not edited to taste. They are reproduced here exactly as they were used.

The published run filled ``{age}`` and ``{sex}`` with the cohort tables' raw
values: ages as decimals ("61.0-year-old") and sex as "M"/"F" at Hospitals A
and C but "male"/"female" at Hospital B. ``build`` inserts whatever it is
given, so passing those raw values reproduces the published prompts; for new
work pass integer ages and "male"/"female".
"""

from __future__ import annotations

#: Findings text per severity class.
FINDINGS: dict[str, tuple[str, ...]] = {
    "Normal": (
        "A healthy, normal brain.",
        "Clear cisterns and symmetric hemispheres.",
        "Unremarkable study.",
    ),
    "Benign": (
        "Chronic changes only.",
        "Old hypodense infarct.",
        "Stable post-operative changes.",
        "Atrophy and widening of sulci (chronic).",
        "Unremarkable study.",
    ),
    "Critical": (
        "Acute intracranial pathology.",
        "Hyperdense hemorrhage, intracranial bleed, hematoma, subarachnoid hemorrhage.",
        "Large mass effect and midline shift.",
        "Hypodense acute infarct, ischemic stroke, edema.",
        "Traumatic skull fracture and hematoma.",
        "Hydrocephalus, ventriculomegaly.",
    ),
}

#: Impression text per endpoint class. Methods: "We mapped the impression to
#: the two endpoint classes."
IMPRESSIONS: dict[str, str] = {
    "Unremarkable": "Unremarkable study.",
    "Remarkable": "Critical acute abnormality.",
}

#: The three prompts a volume is scored against, in order. The last is the
#: remarkable class, which is the one whose similarity becomes the score.
CLASSES: tuple[tuple[str, str], ...] = (
    ("Normal", "Unremarkable"),
    ("Benign", "Unremarkable"),
    ("Critical", "Remarkable"),
)


def build(age: int | float | str, sex: str, severity: str, label: str) -> str:
    """One prompt, for a patient of this age and sex and one clinical class."""
    if severity not in FINDINGS:
        raise KeyError(f"severity must be one of {sorted(FINDINGS)}, got {severity!r}")
    if label not in IMPRESSIONS:
        raise KeyError(f"label must be one of {sorted(IMPRESSIONS)}, got {label!r}")
    return (
        f"A non-contrast brain CT scan of a {age}-year-old {sex}.\n"
        f"Findings: {' '.join(FINDINGS[severity])}\n"
        f"Impression: {IMPRESSIONS[label]}"
    )


def build_all(age: int | float | str, sex: str) -> list[str]:
    """The three class prompts for one patient, in ``CLASSES`` order."""
    return [build(age, sex, severity, label) for severity, label in CLASSES]
