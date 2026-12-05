"""LLM fine-tuning (final phase, Kalpan): QLoRA on the open-source SQL model, tracked in MLflow.

settings  params.yaml -> finetune with defaults
dataset   data/finetune pairs -> chat examples in the engine's exact prompt format (+ refusals), leak checks
evaluate  execution accuracy of any LLM client on golden questions (same engine, same warehouse)
train     QLoRA training (transformers + peft + trl), MLflow run; --dry-run checks everything without a GPU
hf        a local Hugging Face model (base + adapter) as an LLM client, for tuning on the training machine
tune      small search over LoRA rank / alpha / learning rate / epochs, objective = validation accuracy
export    merge adapter -> GGUF -> Q4 quantize -> Ollama Modelfile + model card
vertex    the training job on Vertex AI (one L4 GPU) in our existing GCP project
select    untuned baselines vs fine-tuned models on validation -> the candidate (selection.json)
retrain   one command for the automatic loop: fresh data -> fine-tune (warm start) -> export -> select
"""
