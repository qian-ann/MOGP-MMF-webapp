# ProtT5 模型下载说明

此副本不包含 ProtT5 模型文件。请从官方 Hugging Face 仓库下载：

- [Rostlab/prot_t5_xl_uniref50](https://huggingface.co/Rostlab/prot_t5_xl_uniref50/tree/main)

将以下文件下载到当前目录（`MOGP-MMF-webapp/models/prott5/`）：

- `pytorch_model.bin`（约 11.3 GB）
- `config.json`
- `spiece.model`
- `tokenizer_config.json`
- `special_tokens_map.json`

请保留权重文件名 `pytorch_model.bin`。下载完成后，应用会从该目录加载模型；无需修改默认配置。
