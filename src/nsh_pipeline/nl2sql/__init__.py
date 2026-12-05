"""Text-to-SQL engine (final phase, Kalpan): a plain-English question -> validated SQL -> result.

contracts  UserContext, Intent, Answer (task assigner section 4.2; the API reads Answer fields by name)
llm        LLM clients: Ollama, OpenAI-compatible (vLLM, Vertex AI endpoints), FakeLLM for tests
schema     which governed views a question needs (semantic layer + glossary), PHI-free schema text
prompt     versioned prompt; the SAME format is used for fine-tuning (finetune.dataset) and inference
parse      the model's JSON reply -> Intent
safety     read-only, governed views only, no PHI, tenant scope (Raj's nsh_pipeline.guard when present)
engine     clarify / refuse -> generate -> validate -> repair once -> execute -> Answer; load_engine(params)
ask        CLI: python -m nsh_pipeline.nl2sql.ask "question" --role internal
"""
