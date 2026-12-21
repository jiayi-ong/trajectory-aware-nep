"""Turns every labeller's labels into one final label per step (label batch design).

This package reads one table, all_labels.csv, and the batch config's `reconcile` section. It knows nothing about
sheets, exports or runs, and imports nothing from nep_traj_analysis.human, so either side can change alone.
"""
