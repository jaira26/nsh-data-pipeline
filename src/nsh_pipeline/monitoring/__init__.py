"""Monitoring and retrain decisions (final phase, Raj).

run      python -m nsh_pipeline.monitoring.run --period YYYY-MM
         LLM: accuracy decay on the month's golden questions, Evidently data drift, schema drift against the
         semantic layer, question drift -> reports/monitoring/<period>/decision.json   (read by Hiral's workflow)
denial   python -m nsh_pipeline.monitoring.denial --period YYYY-MM
         denial model: feature drift vs the training split (PSI, KS, chi-square / Jensen-Shannon, Evidently) and
         PR-AUC / recall / precision / F1 once labels arrive
         -> reports/monitoring/denial/<period>/decision.json                          (read by Kalpan's retraining)
schema   both decision.json contracts (published day 1; examples in docs/examples/)
"""
