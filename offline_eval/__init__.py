"""Independent offline evaluator for the GCAG main experiment.

This package implements the frozen offline judging protocol of
``ccfa-workfiles/experiment-design/gcag-oral-study/main-experiment-plan.md``
section 4 (with the k=1 deviation recorded as D15) and ``offline-vqa-spec.md``.

Hard independence rule: this package must never import ``lsda_gca`` (or any of
its submodules).  The score/normalize/filter/aggregate paths only see the
frozen checklist JSON, raw judge JSON, the image manifest and human
corrections.  ``offline_eval.independence`` enforces the rule and is exercised
by the unit tests.

Public CLI (see ``offline_eval.cli``)::

    python -m offline_eval judge     --manifest ... --checklist ... --out ...
    python -m offline_eval score     --judge ... --checklist ... --out ...
    python -m offline_eval filter    --judge ... --checklist ... --out ...
    python -m offline_eval aggregate --judge ... --out ... --bootstrap 5000

The observation judge is GLM-5.3-flash (one call per observation slot, k=1,
temperature 0, fixed max tokens, 1024 PNG display).  ``--mock`` / ``--dry-run``
uses a deterministic offline observer so the whole pipeline is testable
without spending API tokens.
"""

__version__ = "1.0.0"
PROTOCOL = "gcag-offline-v1-k1"

__all__ = ["__version__", "PROTOCOL"]
