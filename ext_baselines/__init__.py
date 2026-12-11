"""External baseline arms for the GCAG comparison (PAG / PromptEnhancer / VisualPrompter).

Every arm in this package is deliberately kept *outside* ``lsda_gca``: it may
import the frozen generation helpers, but the GCAG method code never imports
this package, so ``python -m offline_eval.independence`` keeps holding.
"""

__version__ = "ext-baselines-v1"
