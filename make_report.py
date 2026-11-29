"""Regenerate every result from scratch: history, capture audit, benchmark tables, figures.

    uv run python make_report.py                 # everything
    uv run python make_report.py --no-generate   # keep the committed history
"""

import sys

from histories.scripted import generate
from parse import audit_clio, evaluate

if __name__ == "__main__":
    if "--no-generate" not in sys.argv:
        generate.main()
    audit_clio.main()
    evaluate.main()
