"""Every P1 definitional case in nep_assess.cases holds."""

import pytest

from nep_assess.cases import CASES, Case
from nep_assess.evaluate import run_metric


@pytest.mark.parametrize("case", CASES, ids=[f"{c.metric}: {c.label}" for c in CASES])
def test_case_holds(case: Case) -> None:
    """The pooled output equals the hand-derived value (None = unavailable)."""
    value = run_metric(case.metric, case.inputs, case.params).pooled[case.output].value
    if case.expected is None:
        assert value is None
    else:
        assert value == pytest.approx(case.expected)
