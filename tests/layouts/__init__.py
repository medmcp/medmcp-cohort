"""Layout-robustness corpus for the dataset index.

Every variant in :mod:`tests.layouts.corpus` builds a small synthetic dataset
whose ground truth (people, scan visits, dates, series and their labels) is
recorded *while the files are written*, so the expected values are known by
construction. :mod:`tests.layouts.evaluate` runs the four dataset tools on a
variant and compares; ``tests/test_layout_corpus.py`` turns that into tests and
``python -m tests.layouts.report`` into a markdown table.
"""
