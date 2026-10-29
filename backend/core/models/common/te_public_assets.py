"""Pinned public Gemma files; avoid fetching both monolithic and sharded weights."""

GEMMA_REVISION = "569d9809d0c8b6722d4d31b5a77a2ec7a400650a"
GEMMA_FILES = {
    "config.json": (881, "git_blob_sha1", "7764cbdee9b54f7e0903d329f0647df32c228f64"),
    "model.safetensors.index.json": (24223, "git_blob_sha1", "022daff51a2616bf88f5f0d0eac5dbd525e7cd24"),
    "model-00001-of-00002.safetensors": (4988025760, "sha256", "532d792c9178805064170a3ec485b7dedbfccc6fd297b92c31a6091b6c7e41bf"),
    "model-00002-of-00002.safetensors": (240691728, "sha256", "6d6d9ce84db398fb6e0191f91542e5da0a73da2cb695e172a24edc2146dc8d20"),
    "tokenizer.json": (17525357, "sha256", "3f289bc05132635a8bc7aca7aa21255efd5e18f3710f43e3cdb96bcd41be4922"),
    "tokenizer.model": (4241003, "sha256", "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2"),
    "tokenizer_config.json": (46996, "git_blob_sha1", "36ba12877e7efaba5252f7b17ab337a59d953563"),
    "special_tokens_map.json": (636, "git_blob_sha1", "8d6368f7e735fbe4781bf6e956b7c6ad0586df80"),
}
