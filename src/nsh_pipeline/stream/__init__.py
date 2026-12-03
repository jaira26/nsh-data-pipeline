"""Monthly data feed for the denial-model loop (final phase, Jairaghavendra).

feed    data/processed -> data/stream/<YYYY-MM>/: one month of new data, swipe outcomes held back until
        label_delay_days after the swipe (labels.parquet carries label_available_date)
window  build_latest_window(through_period): the denial training set as known at a month end, in the
        phase-2 splits format (data/training)
"""
