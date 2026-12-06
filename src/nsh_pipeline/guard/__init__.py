"""Guardrails (final phase, Raj): everything between the LLM's SQL and the user's screen.

sql        validate(sql, user, layer) -> Verdict: one read-only SELECT over governed views, known columns,
           no PHI in the output, tenant filter injected by code, LIMIT <= row cap
rules      the stable rule ids every rejection carries (published day 1; never renumbered)
tenants    UserContext and the mock tenant partitions (params.yaml -> guard.tenants)
settings   guard_settings(params): the guard section of params.yaml

Safety lives in code, after the LLM, every time: the prompt may ask the model to behave, the validator makes sure.
"""
