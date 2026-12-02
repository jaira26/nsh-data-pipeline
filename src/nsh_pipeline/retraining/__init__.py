"""Retraining automation and notifications (phase 3, Kalpan). Task assigner §2.6, guidelines §5.3-5.5.

    trigger.py   should this monitoring decision start a retrain? (retrain / skip / defer: guards)
    window.py    newest feed period, the latest data window for retraining, and its summary
    notify.py    alert texts per outcome; CLI for the deploy workflow's "new model deployed" mail
    dispatch.py  start the deploy workflow (GitHub API) and wait for its result
    run.py       CLI: python -m nsh_pipeline.retraining.run  (the monitor -> retrain -> promote -> redeploy loop)

See docs/retraining.md.
"""
