"""ARP data layer (final phase, Jairaghavendra).

warehouse      processed Parquet tables -> read-only DuckDB file with governed views
layer          the semantic layer (semantic_layer/*.yaml): views, columns, metrics, glossary
golden         evaluation questions with golden plan, SQL and expected result (evals/questions.jsonl)
finetune_data  question -> SQL pairs for fine-tuning the LLM (data/finetune/*.jsonl)
"""
