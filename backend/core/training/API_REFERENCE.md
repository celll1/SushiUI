# SushiUI Training Framework - API Reference

**Last Updated**: 2026-09-04

This document provides a comprehensive API reference for all components, classes, methods, and functions in the `backend/core/training` module.

---

## Table of Contents

1. [LatentCache](#latentcache)
2. [BucketManager](#bucketmanager)
3. [VideoBucketManager](#videobucketmanager)
4. [TagGroupManager](#taggroupmanager)
5. [TrainingConfigGenerator](#trainingconfiggenerator)
6. [Utility Functions](#utility-functions)
7. [BaseTrainer](#basetrainer)

---

## Residual DiT topology

Training requests and run YAML carry `dit_rewiring_mode` and
`dit_rewiring_spec`. Defaults and native-layout presets come from
`backend/api/param_defaults.py`. `inherit` follows checkpoint metadata;
`configure` selects an explicit graph or the model preset. Resume requires the
same topology unless `dit_structure_transition: true` explicitly requests a
full-parameter conversion. In that mode `configure` with a null spec flattens
the layout, and `vae_swap_token_policy` selects the hidden lattice. Compatible
named optimizer moments and shared DiT weights survive. See
[structure transitions](../../../docs/decisions/DIT_STRUCTURE_TRANSITIONS.md).
Supported architectures are published by
`GET /api/v1/schema/dit-rewiring`; this list does not enable NAR training for
YuE2 or generation-only Music 3 training. Existing per-architecture training
method gates still apply.

New Anima presets use one `[2,26)` region with nearest delta restoration and
parent-average RoPE. Compatible leak-free full-passthrough VAE swaps additionally
save a parent-token lift; this path requires Full FT. Explicit structure
conversion migrates the named optimizer state; ordinary resume retains the exact saved topology. See
[Anima parent-token training](../../../docs/guides/ANIMA_PARENT_TOKEN_UNET_TRAINING.md).

See [the residual topology contract](../../../docs/guides/DIT_REWIRING_DESIGN.md)
for metadata, graphical editing, configuration refusals, measured Qwen behavior
and the provisional non-Qwen verification boundary.

## Anima stagewise partition execution

Anima Full requests additionally expose `anima_partition_execution` and
`anima_stagewise_position_scale`, with defaults supplied by
`backend/api/param_defaults.py`. The opt-in stagewise architecture and its
fixed-position coefficient persist in checkpoint metadata; generation restores
them rather than inferring them from the tile count. See
[the parameter guide](TRAINING_PARAMS_GUIDE.md#anima-stagewise-partition-execution) and
[bounded CPU acceptance](../../../docs/audits/ANIMA_STAGEWISE_G1_20261107.md).

## LatentCache

**File**: `latent_cache.py`

Manages disk cache for VAE latents and optionally text embeddings to reduce VRAM usage during training.

### Cache Directory Structure

```
cache/datasets/{dataset_unique_id}/
└── {namespace}/                       # architecture identity, e.g. sdxl__c4__dtfloat16
    ├── vae-{latent_hash}/             # ONE per VAE that has encoded this dataset
    │   ├── latents/
    │   │   ├── {image_hash}.pt        # image, video-clip and audio entries
    │   │   └── ...
    │   └── cache_info.json
    ├── vae-{another_latent_hash}/     # kept, not deleted, when the VAE changes
    │   └── ...
    └── text_embeddings/               # (optional) VAE-INDEPENDENT, so one level up
        ├── {caption_hash}_clip1.pt
        ├── {caption_hash}_clip2.pt    (SDXL only)
        ├── {caption_hash}_pooled.pt   (SDXL only)
        └── ...
```

Two components, built by two functions, because they have different scopes:

- `build_cache_namespace(arch, te_type, latent_channels, latent_dtype)` — the
  architecture identity, **shared with the text-embedding cache**. It carries no
  VAE token: text embeddings do not depend on the VAE, and a token here would
  orphan them on every VAE switch.
- `vae_cache_namespace(vae_latent_hash)` — `vae-<latent_hash>`, on the latents
  only. The hash is `module_latent_hash()` of the **live VAE module** (weights +
  normalisation config), never `ResolvedVAE.latent_hash`: the two are not
  comparable, a native run has no `ResolvedVAE` at all, and the family name is
  deliberately absent from the path so the same VAE addresses one directory
  whether or not that run declared a swap.

**Why the VAE is in the path and not only in the stamp.** Both were true at
different times. A stamp alone means one directory per dataset, so alternating
between two VAEs re-encodes the whole dataset every time — the cost of a VAE
comparison is then paid on each leg of the round trip. With the VAE in the path,
switching away and back is free; what the switch leaves behind is kept, never
deleted, and reported (see below).

The hash is used **whole**: `latent_space_hash` already truncates to 16 hex, and
`validate()` would still catch a prefix collision — it compares the full value
the stamp records — but the colliding VAEs would share one directory and resume
deleting each other's latents, which is the thrash this path component removes.
`vae-unknown` is the shared bucket for runs whose VAE cannot be hashed at all
(`module_latent_hash` returned `None`); it is the stamp that separates them,
which is why an unverifiable run drops the stamp instead of writing one — and
why two unhashable runs in a row are separated by nothing but the warning.

`cache_info.json` (below) remains the **last line of defence**, for what the path
cannot separate: the `vae-unknown` bucket, a directory written before identities
were recorded, and `audio_vae`, whose latents share the LTX-2.3 / MiniMax-H3
clip records.

#### `list_vae_namespaces`

```python
def list_vae_namespaces(base_cache_dir: str, dataset_unique_id: str) -> List[Dict]
```

Every `vae-*` latent namespace on disk for one dataset, across all architecture
namespaces: `path`, `namespace`, `vae_namespace`, `entries`, `bytes`, and
`vae_latent_hash` / `vae_family` / `model_path` / `created_at` read from each
stamp. One `scandir` per directory (on Windows the size comes from the directory
entry, so no per-file `stat`).

`BaseTrainer._setup_latent_caches` calls it per dataset and logs the namespaces
this run is **not** using, with their size and the VAE that wrote them.
**Nothing here deletes them** — that is the point of the layout.

It is also the only enumerator behind `GET`/`DELETE
/datasets/{id}/latent-cache`, which is where a namespace is inspected and
reclaimed (see `openapi.yaml` for that contract: a delete target must come from
this listing, and rebuilding a cache *is* deleting it — the next run with
`latent_encoding_mode: pre_encoded_cache` re-encodes what is missing).

### Constructor

```python
LatentCache(
    dataset_unique_id: str,
    base_cache_dir: str = None,
    namespace: str = None,
    vae_namespace: str = None
)
```

**Parameters**:
- `dataset_unique_id` (str): Dataset unique ID (UUID)
- `base_cache_dir` (str, optional): Base directory for cache. Defaults to user settings (`cache/datasets`)
- `namespace` (str, optional): Architecture identity component (see
  `build_cache_namespace`). With it the cache lives under
  `{base}/{dataset_id}/{namespace}/`; without it the legacy
  `{base}/{dataset_id}/` layout is used, and those entries are unlabeled and
  must not be shared across architectures.
- `vae_namespace` (str, optional): VAE identity component (see
  `vae_cache_namespace`), which applies to the **latents only** —
  `embeddings_dir` stays at the architecture level either way.

**Behavior**:
- Automatically creates cache directories (`latents/`, `text_embeddings/`)
- If `base_cache_dir` is None, fetches from `UserSettings.cache_dir` via database

**Example**:
```python
from core.training.latent_cache import LatentCache

cache = LatentCache(dataset_unique_id="a1b2c3d4-...")
# Cache dir: cache/datasets/a1b2c3d4-.../
```

### Instance Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `dataset_unique_id` | str | Dataset UUID |
| `arch_cache_dir` | Path | `{base}/{dataset_id}/{namespace}` — shared by every VAE |
| `cache_dir` | Path | This VAE's cache root (`arch_cache_dir/{vae_namespace}`) |
| `latents_dir` | Path | Latent tensors directory |
| `embeddings_dir` | Path | Text embeddings directory — under `arch_cache_dir`, **not** under `cache_dir` |
| `cache_info_path` | Path | Path to `cache_info.json` |

### Static Methods

#### `compute_image_hash`

```python
@staticmethod
def compute_image_hash(image_path: str, width: int, height: int) -> str
```

Compute hash for image cache key (includes dimensions for bucketing).

**Parameters**:
- `image_path` (str): Path to image
- `width` (int): Target width
- `height` (int): Target height

**Returns**:
- `str`: MD5 hash string

**Example**:
```python
hash_key = LatentCache.compute_image_hash("dataset/img001.png", 1024, 1024)
# Returns: "a1b2c3d4e5f6..."
```

#### `compute_caption_hash`

```python
@staticmethod
def compute_caption_hash(caption: str) -> str
```

Compute hash for caption cache key.

**Parameters**:
- `caption` (str): Text caption

**Returns**:
- `str`: MD5 hash string

### Instance Methods

#### `save_latent`

```python
def save_latent(
    self,
    image_path: str,
    width: int,
    height: int,
    latents: torch.Tensor,
    skip_existing: bool = True
) -> bool
```

Save VAE latents to cache.

**Parameters**:
- `image_path` (str): Source image path
- `width` (int): Target width
- `height` (int): Target height
- `latents` (torch.Tensor): Latent tensor `[1, C, H/8, W/8]` where C=4 (SD/SDXL) or C=16 (Z-Image)
- `skip_existing` (bool): If True, skip if cache file already exists (default: True)

**Returns**:
- `bool`: True if saved (new file), False if skipped (existing file)

**Cache File Format**:
```python
{
    'latents': torch.Tensor,  # [1, C, H/8, W/8]
    'image_path': str,
    'width': int,
    'height': int,
    'created_at': str  # ISO 8601 timestamp
}
```

**Example**:
```python
was_saved = cache.save_latent(
    image_path="dataset/img001.png",
    width=1024,
    height=1024,
    latents=latent_tensor,
    skip_existing=True
)
```

#### `has_latent`

```python
def has_latent(
    self,
    image_path: str,
    width: int,
    height: int,
) -> bool
```

Check if latent exists in cache WITHOUT loading it.

**Parameters**:
- `image_path` (str): Source image path
- `width` (int): Target width
- `height` (int): Target height

**Returns**:
- `bool`: True if latent is cached, False otherwise

**Example**:
```python
if cache.has_latent("dataset/img001.png", 1024, 1024):
    latent = cache.load_latent("dataset/img001.png", 1024, 1024)
else:
    # Encode and save new latent
    latent = encode_image(...)
    cache.save_latent("dataset/img001.png", 1024, 1024, latent)
```

#### `load_latent`

```python
def load_latent(
    self,
    image_path: str,
    width: int,
    height: int,
    device: str = 'cuda'
) -> Optional[torch.Tensor]
```

Load VAE latents from cache.

**Parameters**:
- `image_path` (str): Source image path
- `width` (int): Target width
- `height` (int): Target height
- `device` (str): Device to load tensor to (default: 'cuda')

**Returns**:
- `torch.Tensor | None`: Latent tensor or None if not cached

**Example**:
```python
latent = cache.load_latent("dataset/img001.png", 1024, 1024, device='cuda')
if latent is None:
    # Cache miss - need to encode
    latent = vae.encode(image)
```

#### `save_text_embeddings`

```python
def save_text_embeddings(
    self,
    caption: str,
    text_embeddings: torch.Tensor,
    pooled_embeddings: Optional[torch.Tensor] = None,
    text_embeddings_2: Optional[torch.Tensor] = None
)
```

Save text embeddings to cache.

**Parameters**:
- `caption` (str): Text caption
- `text_embeddings` (torch.Tensor): Text embeddings from first encoder `[1, 77, 768]` (SD1.5/SDXL CLIP-L)
- `pooled_embeddings` (torch.Tensor, optional): Pooled embeddings (SDXL only) `[1, 1280]`
- `text_embeddings_2` (torch.Tensor, optional): Text embeddings from second encoder (SDXL only) `[1, 77, 1280]`

**Saved Files**:
- `{caption_hash}_clip1.pt`: First encoder embeddings (always)
- `{caption_hash}_pooled.pt`: Pooled embeddings (SDXL only)
- `{caption_hash}_clip2.pt`: Second encoder embeddings (SDXL only)

**Example**:
```python
# SD1.5
cache.save_text_embeddings(
    caption="1girl, anime",
    text_embeddings=clip_embeddings
)

# SDXL
cache.save_text_embeddings(
    caption="1girl, anime",
    text_embeddings=clip_l_embeddings,
    pooled_embeddings=pooled,
    text_embeddings_2=clip_g_embeddings
)
```

#### `load_text_embeddings`

```python
def load_text_embeddings(
    self,
    caption: str,
    is_sdxl: bool = False,
    device: str = 'cuda'
) -> Optional[Tuple[torch.Tensor, ...]]
```

Load text embeddings from cache.

**Parameters**:
- `caption` (str): Text caption
- `is_sdxl` (bool): Whether to load SDXL embeddings (includes pooled and clip2)
- `device` (str): Device to load tensors to

**Returns**:
- For SD1.5: `(text_embeddings,)` - Tuple with 1 element
- For SDXL: `(text_embeddings, pooled_embeddings)` - Tuple with 2 elements
- `None` if not cached

**Example**:
```python
# SD1.5
embeddings = cache.load_text_embeddings("1girl", is_sdxl=False)
if embeddings:
    text_emb = embeddings[0]

# SDXL
embeddings = cache.load_text_embeddings("1girl", is_sdxl=True)
if embeddings:
    text_emb, pooled_emb = embeddings
```

#### `save_cache_info`

```python
def save_cache_info(
    self,
    model_path: str,
    model_type: str,
    item_count: int,
    training_dtype: str = 'unknown',
    vae_latent_hash: Optional[str] = None,
    vae_family: Optional[str] = None
)
```

Save cache metadata to `cache_info.json` (written to a temp file and
`os.replace`d, so a crash cannot leave a torn stamp that reads as absent and
costs a whole re-encode). Called by `BaseTrainer._setup_latent_caches` for a
cache with no entries — after a mismatch has been discarded, so the recorded
identity is true of every file present even if the encode pass is interrupted.

**Not** called when this run's VAE could not be hashed: the run then deletes any
existing stamp instead, keeps the latents, and warns. An unverifiable run must
neither destroy a cache nor leave a stamp a later run would trust.

**Parameters**:
- `model_path` (str): Path to base model
- `model_type` (str): Model type ('sdxl', 'sd15', 'sd', 'zimage', 'z-image')
- `item_count` (int): Number of items in dataset
- `training_dtype` (str): Training dtype, as `str(trainer.training_dtype)` writes it
  (`'torch.bfloat16'`, `'torch.float16'`, ...); the comparison in `validate()` is a
  plain string equality, so a caller that normalises the prefix away will not match
- `vae_latent_hash` (str | None): `module_latent_hash()` of the encoding VAE —
  the same value `vae_cache_namespace` puts in the path, recorded whole so
  `validate()` can catch what the path cannot separate. `None` = not computable
- `vae_family` (str | None): VAE family name, for the mismatch log only

**Metadata Format**:
```json
{
    "dataset_unique_id": "a1b2c3d4-...",
    "namespace": "sdxl__c4__dtfloat16",
    "vae_namespace": "vae-e9a645c32c26a19e",
    "model_path": "models/model.safetensors",
    "model_type": "sdxl",
    "training_dtype": "torch.bfloat16",
    "vae_latent_hash": "e9a645c32c26a19e",
    "vae_family": null,
    "created_at": "2025-12-15T10:30:00.000Z",
    "item_count": 150
}
```

**Example**:
```python
from core.training.vae_swap import module_latent_hash

cache.save_cache_info(
    model_path="models/sdxl_base.safetensors",
    model_type="sdxl",
    item_count=150,
    training_dtype=str(trainer.training_dtype),
    vae_latent_hash=module_latent_hash(vae)
)
```

#### `load_cache_info`

```python
def load_cache_info(self) -> Optional[Dict]
```

Load cache metadata from `cache_info.json`.

**Returns**:
- `dict | None`: Cache info dict or None if not exists

**Example**:
```python
info = cache.load_cache_info()
if info:
    print(f"Model: {info['model_path']}")
    print(f"Type: {info['model_type']}")
```

#### `validate` / `is_valid`

```python
def validate(
    self,
    model_path: str,
    model_type: str,
    training_dtype: str = 'unknown',
    vae_latent_hash: Optional[str] = None
) -> Optional[str]   # mismatch code, or None when valid

def is_valid(...) -> bool   # validate(...) is None
```

Check whether this cache fits the current run. `validate` names the mismatch so
the caller can price it; `is_valid` is the same check with the reason dropped.

**Parameters**:
- `model_path` (str): Current model path
- `model_type` (str): Current model type
- `training_dtype` (str): Current training dtype
- `vae_latent_hash` (str | None): This run's VAE identity, or `None` when it
  could not be computed

**Returns**:
- `str | None`: the first mismatch code below, or `None` when the cache is valid
  (`is_valid` returns the corresponding bool)

**Mismatch codes**, in the order they are checked:

| Code | Meaning | What the latents are worth |
|---|---|---|
| `no_cache_info` | no `cache_info.json`, or it records no `model_path` | Unknown VAE — discard |
| `vae_identity` | recorded identity differs, or either side is unavailable | Wrong latent space — discard |
| `model_type` | recorded arch differs | Still this VAE's latents — keep |
| `training_dtype` | recorded dtype differs | Still this VAE's latents — keep; every arch's `train_step` casts a loaded latent to `training_dtype` |

A differing `model_path` is **reported and tolerated**: latents depend on the
VAE, not on which checkpoint carried it, so two bases sharing a VAE reuse one
cache.

**Important Notes**:
- **This method also checks if cache exists** (returns `'no_cache_info'` if `cache_info.json` is missing)
- No separate `exists()` method is needed
- Only `no_cache_info` / `vae_identity` justify `discard_latents()`. Do not
  respond to any code by merely skipping reads: the video/audio paths decide a
  cache hit with `load_*`, never with `has_*`

**Example**:
```python
dtype_str = str(trainer.training_dtype)  # 'torch.bfloat16', as save_cache_info records it
if cache.validate(model_path, model_type, dtype_str, vae_latent_hash=vae_hash) in (
        "vae_identity", "no_cache_info"):
    cache.discard_latents()
```

#### `validate_cache_format`

```python
def validate_cache_format(
    self,
    expected_channels: int = 4,
    sample_count: int = 5
) -> bool
```

Validate cache format by randomly sampling cached latents.

**Parameters**:
- `expected_channels` (int): Expected number of latent channels (4 for SD/SDXL, 16 for Z-Image)
- `sample_count` (int): Number of random samples to check

**Returns**:
- `bool`: True if cache format is valid, False otherwise

**Validation Checks**:
- At least 1 cached latent file exists
- Random sample can be loaded
- Latent is 4D tensor `[B, C, H, W]`
- Channel count matches `expected_channels`

**Example**:
```python
expected_channels = 16 if is_zimage else 4
if cache.validate_cache_format(expected_channels=expected_channels, sample_count=5):
    print("Cache format is valid")
else:
    print("Cache format validation failed, regenerating...")
```

#### `discard_latents`

```python
def discard_latents(self) -> int
```

Delete every cached latent (`latents/*.pt`, image + video-clip + audio) and the
`cache_info.json` stamp; returns the number of files removed. Text embeddings
are kept — they do not depend on the VAE, and they live outside `cache_dir`.

Only this run's `vae-<hash>` directory is ever touched: the caches other VAEs
wrote for the same dataset are not reachable from here, and no code path deletes
them.

Used by `BaseTrainer._setup_latent_caches` when `validate()` returns
`vae_identity` or `no_cache_info`. **This is the durable note on why deletion
and not an "ignore these entries" flag** — a flag misses the
`load_clip_record` / `load_clip_latent` / `load_audio_latent` hit tests (video,
audio), leaves keys the run never visits (other buckets, dropped items) in
place, and survives only in memory, so an interrupted run would leave a stamp
that lies about what is on disk.

The invariant it buys — *every latent present was written by the VAE the stamp
names* — holds for one run at a time. **Two runs sharing a dataset + namespace
must not run concurrently**: the second one's `discard_latents()` deletes files
the first is still writing, and the first then re-encodes them (through
`_regenerate_single_latent`) into a directory the second one has stamped. There
is no lock; run such pairs sequentially, or give them different namespaces.

**Example**:
```python
if not cache.is_valid(model_path, model_type, dtype_str, vae_latent_hash=vae_hash):
    removed = cache.discard_latents()
    print(f"Discarded {removed} latents encoded by another VAE")
```

#### `clear`

```python
def clear(self)
```

Clear all cached data (removes all files, recreates directories).

**Example**:
```python
cache.clear()
```

---

## BucketManager

**File**: `bucketing.py`

Manages aspect ratio bucketing for training datasets with multiple resolution support.

### Constructor

```python
BucketManager(
    base_resolutions: List[int],
    divisibility: int = 8,
    strategy: Literal["resize", "crop", "random_crop"] = "resize",
    multi_resolution_mode: Literal["max", "random"] = "max",
    separate_by_reference: bool = False
)
```

**Parameters**:
- `base_resolutions` (List[int]): List of base resolutions (e.g., `[512, 768, 1024]`)
- `divisibility` (int): All dimensions must be divisible by this (default: 8 for VAE)
- `strategy` (Literal): How to handle oversized images:
  - `"resize"`: Resize image to fit bucket
  - `"crop"`: Center crop to bucket size
  - `"random_crop"`: Random crop to bucket size
- `multi_resolution_mode` (Literal): How to assign images when multiple resolutions specified:
  - `"max"`: Use largest resolution that fits the image (minimizes cropping, default)
  - `"random"`: Randomly select from available resolutions
- `separate_by_reference` (bool): Key buckets by `(resolution, has_reference)` so
  a batch is uniform in reference status as well as size (default: False)

**Example**:
```python
from core.training.bucketing import BucketManager

bucket_manager = BucketManager(
    base_resolutions=[1024],
    divisibility=8,
    strategy="resize",
    multi_resolution_mode="max"
)
```

### Instance Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `base_resolutions` | List[int] | Sorted list of base resolutions |
| `divisibility` | int | Dimension divisibility requirement |
| `strategy` | str | Image handling strategy |
| `multi_resolution_mode` | str | Multi-resolution assignment mode |
| `bucket_lists` | Dict[int, List[BucketResolution]] | Pre-generated bucket lists per resolution |
| `buckets` | Dict[BucketResolution, List[Dict]] | Images assigned to each bucket |

### Instance Methods

#### `assign_image_to_bucket`

```python
def assign_image_to_bucket(
    self,
    image_path: str,
    width: int,
    height: int,
    caption: str = "",
    target_resolution: Optional[int] = None,
    dataset_unique_id: Optional[str] = None,
    has_reference: bool = False,
    reference_images: Optional[list] = None,
    forced_bucket: Optional[BucketResolution] = None,
) -> Tuple[BucketKey, Dict]
```

Assign an image to the best bucket.

**Parameters**:
- `image_path` (str): Path to image file
- `width` (int): Image width
- `height` (int): Image height
- `caption` (str): Image caption (default: "")
- `target_resolution` (int, optional): Specific resolution to use (or None for auto)
- `dataset_unique_id` (str, optional): Dataset UUID (for cache management)
- `has_reference` (bool): Item carries reference images (default: False)
- `reference_images` (list, optional): Reference image entries for the item
- `forced_bucket` (BucketResolution, optional): Bypass selection and use this bucket

**Returns**:
- `Tuple[BucketKey, Dict]`: (bucket key, image_info). The key is a
  `BucketResolution`, or `(BucketResolution, has_reference)` when the manager
  was built with `separate_by_reference=True`.

**Image Info Dict**:
```python
{
    "image_path": str,
    "caption": str,
    "original_width": int,
    "original_height": int,
    "bucket_width": int,
    "bucket_height": int,
    "target_resolution": int,
    "dataset_unique_id": str  # (if provided)
}
```

**Example**:
```python
bucket, image_info = bucket_manager.assign_image_to_bucket(
    image_path="dataset/img001.png",
    width=1200,
    height=800,
    caption="1girl, anime",
    dataset_unique_id="a1b2c3d4-..."
)

print(f"Assigned to bucket: {bucket.width}x{bucket.height}")
print(f"Original size: {image_info['original_width']}x{image_info['original_height']}")
```

#### `get_bucket_counts`

```python
def get_bucket_counts(self) -> Dict[str, int]
```

Get count of images in each bucket.

**Returns**:
- `Dict[str, int]`: Mapping of `"{width}x{height}"` → count

**Example**:
```python
counts = bucket_manager.get_bucket_counts()
# {'1024x1024': 50, '1024x768': 30, '768x1024': 20}
```

#### `get_all_items`

```python
def get_all_items(self) -> List[Dict]
```

Get all items across all buckets (shuffled).

**Returns**:
- `List[Dict]`: List of all image info dicts (shuffled)

**Example**:
```python
all_items = bucket_manager.get_all_items()
for item in all_items:
    print(item["image_path"], item["bucket_width"], item["bucket_height"])
```

#### `get_items_by_bucket`

```python
def get_items_by_bucket(self) -> Dict[BucketKey, List[Dict]]
```

Get items grouped by bucket.

**Returns**:
- `Dict[BucketResolution, List[Dict]]`: Copy of buckets dict

**Example**:
```python
by_bucket = bucket_manager.get_items_by_bucket()
for bucket, items in by_bucket.items():
    print(f"Bucket {bucket.width}x{bucket.height}: {len(items)} images")
```

#### `shuffle_buckets`

```python
def shuffle_buckets(self)
```

Shuffle items within each bucket (in-place).

**Example**:
```python
bucket_manager.shuffle_buckets()
```

#### `build_batch_indices`

```python
def build_batch_indices(self, batch_size: int) -> List[List[Dict]]
```

Build batch indices for training.

**Parameters**:
- `batch_size` (int): Number of items per batch

**Returns**:
- `List[List[Dict]]`: List of batches, where each batch is a list of image info dicts

**Behavior**:
- Groups items from the same bucket into batches of `batch_size`
- Ensures all items in a batch have the same resolution
- Shuffles the batches (not the items within batches)

**Example**:
```python
batches = bucket_manager.build_batch_indices(batch_size=4)
for batch in batches:
    print(f"Batch: {len(batch)} images, resolution: {batch[0]['bucket_width']}x{batch[0]['bucket_height']}")
```

### Helper Functions

#### `get_bucket_sizes`

```python
def get_bucket_sizes(resolution: int = 512, divisibility: int = 8) -> List[BucketResolution]
```

Generate bucket sizes for a given base resolution.

**Parameters**:
- `resolution` (int): Base resolution (e.g., 512, 768, 1024)
- `divisibility` (int): All dimensions must be divisible by this

**Returns**:
- `List[BucketResolution]`: List of bucket resolutions scaled from SDXL base (1024x1024)

**Example**:
```python
from core.training.bucketing import get_bucket_sizes

buckets_512 = get_bucket_sizes(resolution=512, divisibility=8)
# Returns scaled versions of SDXL buckets
```

#### `get_bucket_for_image_size`

```python
def get_bucket_for_image_size(
    width: int,
    height: int,
    bucket_list: Optional[List[BucketResolution]] = None,
    resolution: Optional[int] = None,
    divisibility: int = 8
) -> BucketResolution
```

Find the best bucket for an image size.

**Parameters**:
- `width` (int): Image width
- `height` (int): Image height
- `bucket_list` (List[BucketResolution], optional): Pre-generated bucket list
- `resolution` (int, optional): Base resolution if bucket_list not provided
- `divisibility` (int): Dimension divisibility requirement

**Returns**:
- `BucketResolution`: Best matching bucket resolution

**Example**:
```python
from core.training.bucketing import get_bucket_for_image_size

bucket = get_bucket_for_image_size(1200, 800, resolution=1024)
print(f"Best bucket: {bucket.width}x{bucket.height}")
```

---

## VideoBucketManager

**File**: `bucketing.py`

Temporal bucketing for video clips. A standalone sibling of `BucketManager`: it
keys buckets by the pair `(spatial_bucket, clip_length)`, so a batch drawn from
one bucket is uniform in both the spatial size and the frame count, which is
what lets the 5D latents stack. It reuses a `BucketManager` internally for the
spatial bucket lists only and never mutates the image path.

### Constructor

```python
VideoBucketManager(
    base_resolutions: List[int],
    divisibility: Optional[int] = None,
    allowed_clip_lengths: Optional[List[int]] = None,
    stride: int = 1,
    multi_resolution_mode: Literal["max", "random"] = "max",
    temporal_spec: Optional[TemporalSpec] = None,
)
```

**Parameters**:
- `base_resolutions` (List[int]): Base resolutions for the spatial buckets
- `divisibility` (int, optional): Spatial divisibility; defaults to the
  `temporal_spec`'s `pixel_align`, or the LTX spatial divisibility when no spec
  is given. Video callers pass 32.
- `allowed_clip_lengths` (List[int], optional): Candidate frame counts. Filtered
  through `is_valid_clip_length` against `temporal_spec`; defaults to the spec's
  `default_clip_lengths`, or `DEFAULT_CLIP_LENGTHS` when no spec is given.
- `stride` (int): Frame stride used when picking a clip length (minimum 1)
- `multi_resolution_mode` (Literal): Passed through to the internal `BucketManager`
- `temporal_spec` (TemporalSpec, optional): Per-architecture temporal rules.
  `None` selects the LTX-2.3 index-sampled rule this class shipped with
  (`core.models.components.wiring.TemporalSpec`).

### Instance Methods

| Method | Description |
|---|---|
| `select_spatial_bucket(width, height, target_resolution=None)` | Spatial `BucketResolution` for a clip; no state mutation |
| `pick_clip_length(num_frames, stride=None, source_fps=None)` | Clip length from this manager's allowed set, stride and temporal spec |
| `assign_video_to_bucket(video_path, width, height, num_frames, caption="", stride=None, fps=None, target_resolution=None, dataset_unique_id=None)` | Assigns an item and returns `((BucketResolution, clip_length), video_info)`; the chosen bucket and clip length are in the info dict so the caller can build the clip cache key from the actual window used |
| `clip_cache_params(...)` | Keys matching `LatentCache.compute_clip_hash` / `save_clip_latent` |
| `get_bucket_counts()`, `get_items_by_bucket()`, `shuffle_buckets()`, `build_batch_indices(batch_size)` | As on `BucketManager`, but keyed by `(BucketResolution, clip_length)` |

Module-level helpers for the same rules: `is_valid_clip_length`, `clip_span`,
`pick_clip_length`, `get_video_spatial_bucket`, `clip_cache_key_extras`.

---

## TagGroupManager

**File**: `tag_group_utils.py`

Manages tag groups for caption processing (categorization, shuffle, dropout).

### Constructor

```python
TagGroupManager(tag_group_dir: str = "taglist", enable_gelbooru: bool = False)
```

**Parameters**:
- `tag_group_dir` (str): Directory containing tag group JSON files (default: "taglist")
- `enable_gelbooru` (bool): Also load the gelbooru supplement from `taglist_gel/`
  (training only, to reduce "Unknown" tags; larger vocabulary, more noise)

**Behavior**:
- Automatically loads tag groups from JSON files
- If relative path, resolves from project root
- Adds hardcoded Rating and Quality tags

**Example**:
```python
from core.training.tag_group_utils import TagGroupManager

tag_manager = TagGroupManager(tag_group_dir="taglist")
```

### Instance Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `tag_group_dir` | Path | Directory containing JSON files |
| `tag_groups` | Dict[str, Set[str]] | Mapping of group name → set of tags |
| `_tag_to_group_cache` | Dict[str, str] | Mapping of normalized tag → group name |

### Hardcoded Tag Groups

**Rating Tags**:
```python
{'general', 'sensitive', 'questionable', 'explicit',
 'rating:general', 'rating:sensitive', 'rating:questionable', 'rating:explicit'}
```

**Quality Tags**:
```python
{'best quality', 'high quality', 'great quality', 'normal quality',
 'low quality', 'worst quality', 'masterpiece', 'amazing quality'}
```

### Instance Methods

#### `load_tag_groups`

```python
def load_tag_groups(self)
```

Load tag groups from JSON files (called automatically in `__init__`).

**Expected JSON Format**:
```json
{
    "tag_name_1": count,
    "tag_name_2": count,
    ...
}
```

**Loaded Groups** (from `taglist/` directory):
- `Character.json` → Character tags
- `General.json` → General tags
- `Copyright.json` → Copyright tags
- `Artist.json` → Artist tags
- `Meta.json` → Meta tags

#### `get_tag_group`

The following tag identifiers are synthetic examples. Expected categories assume
a local dictionary declaring those example identifiers; they are not live lookup results.

```python
def get_tag_group(self, tag: str) -> Optional[str]
```

Get group name for a tag.

**Parameters**:
- `tag` (str): Tag string (case-insensitive, handles underscores/escapes)

**Returns**:
- `str | None`: Group name or None if not found

**Example**:
```python
group = tag_manager.get_tag_group("example_character_a")
# Returns: "Character"

group = tag_manager.get_tag_group("long hair")
# Returns: "General"

group = tag_manager.get_tag_group("masterpiece")
# Returns: "Quality"
```

#### `is_person_count_tag`

```python
def is_person_count_tag(self, tag: str) -> bool
```

Check if tag is a person count tag.

**Parameters**:
- `tag` (str): Tag string

**Returns**:
- `bool`: True if tag is a person count tag

**Person Count Tags**:
```python
{'no_humans', 'solo', 'group', 'still_life', 'multiple_girls', 'multiple_boys',
 '1girl', '2girls', '3girls', ..., '1boy', '2boys', ..., '1other', '2others', ...}
```

**Example**:
```python
is_person_count = tag_manager.is_person_count_tag("1girl")
# Returns: True

is_person_count = tag_manager.is_person_count_tag("long hair")
# Returns: False
```

#### `categorize_tags`

```python
def categorize_tags(self, tags: List[str]) -> Dict[str, List[str]]
```

Categorize tags by group.

**Parameters**:
- `tags` (List[str]): List of tags

**Returns**:
- `Dict[str, List[str]]`: Mapping of group name → list of tags

**Example**:
```python
tags = ["example_character_a", "long hair", "masterpiece", "example_work"]
categorized = tag_manager.categorize_tags(tags)
# {
#     "Character": ["example_character_a"],
#     "General": ["long hair"],
#     "Quality": ["masterpiece"],
#     "Copyright": ["example_work"]
# }
```

#### `shuffle_by_groups`

```python
def shuffle_by_groups(
    self,
    tokens: List[str],
    groups_to_shuffle: List[str],
    keep_first_n: int = 0,
    exclude_person_count: bool = False,
    shuffle_together: bool = False,
    rng: Optional[random.Random] = None,
) -> List[str]
```

Shuffle tokens by tag groups.

**Parameters**:
- `tokens` (List[str]): List of tokens (comma-separated tags)
- `groups_to_shuffle` (List[str]): List of group names to shuffle (e.g., `["Character", "General"]`)
- `keep_first_n` (int): Number of first tokens to keep unshuffled (default: 0)
- `exclude_person_count` (bool): Exclude person count tags from General group shuffling (default: False)
- `shuffle_together` (bool): Shuffle all selected groups together vs within each group (default: False)
- `rng` (random.Random, optional): Random number generator for reproducibility

**Returns**:
- `List[str]`: Shuffled token list

**Example**:
```python
tokens = ["1girl", "example_character_a", "long hair", "red bow", "example_work"]
shuffled = tag_manager.shuffle_by_groups(
    tokens=tokens,
    groups_to_shuffle=["General"],
    keep_first_n=1,
    exclude_person_count=True
)
# Possible result: ["1girl", "example_character_a", "red bow", "long hair", "example_work"]
# Note: "1girl" kept (keep_first_n=1), "example_character_a" and "example_work" not shuffled (not in General)
```

### Helper Functions

#### `normalize_tag_for_matching`

```python
def normalize_tag_for_matching(tag: str) -> str
```

Normalize tag for matching purposes (lowercase, remove escapes, underscores → spaces).

**Parameters**:
- `tag` (str): Tag string

**Returns**:
- `str`: Normalized tag

**Normalization Rules**:
- Remove backslash escapes: `\\` → ` `
- Replace underscores with spaces: `_` → ` `
- Lowercase

**Example**:
```python
from core.training.tag_group_utils import normalize_tag_for_matching

normalized = normalize_tag_for_matching("example_character_a")
# Returns: "example character a"

normalized = normalize_tag_for_matching("example_character_b_\\(example_work\\)")
# Returns: "example character b (example work)"
```

#### `normalize_tag_for_output`

```python
def normalize_tag_for_output(tag: str) -> str
```

Normalize tag for output (standardize to escaped parentheses format).

**Target Format**: `"tag \\(qualifier\\)"`

**Parameters**:
- `tag` (str): Tag string

**Returns**:
- `str`: Normalized tag for output

**Example**:
```python
from core.training.tag_group_utils import normalize_tag_for_output

output = normalize_tag_for_output("example_character_b_(example_work)")
# Returns: "example character b \\(example work\\)"

output = normalize_tag_for_output("long_hair")
# Returns: "long hair"
```

#### `get_tag_group_manager`

```python
def get_tag_group_manager(
    tag_group_dir: str = "taglist",
    enable_gelbooru: bool = False
) -> TagGroupManager
```

Get or create tag group manager (cached globally).

**Parameters**:
- `tag_group_dir` (str): Directory containing tag group JSON files
- `enable_gelbooru` (bool): Enable the gelbooru supplement; once enabled it stays
  enabled for the session

**Returns**:
- `TagGroupManager`: Cached instance

**Example**:
```python
from core.training.tag_group_utils import get_tag_group_manager

tag_manager = get_tag_group_manager()
```

---

## TrainingConfigGenerator

**File**: `training_config.py`

Generates YAML configuration files for ai-toolkit-based training.

### Static Methods

#### `generate_lora_config`

```python
@staticmethod
def generate_lora_config(
    p: Optional[Dict[str, Any]] = None,
    *,
    run_name: str,
    base_model_path: str,
    output_dir: str,
    dataset_path: str = "",
    dataset_configs: Optional[List[Dict[str, Any]]] = None,
    sample_prompts: Optional[list] = None,
    caption_processing: Optional[Dict[str, Any]] = None,
    **legacy_kwargs: Any,
) -> str
```

Generate LoRA training configuration YAML.

**Parameters**:
- `p` (Dict, optional): The training parameters dict — normally
  `TrainingRunCreateRequest.model_dump()`. Every knob not named below
  (`total_steps`/`epochs`, `batch_size`, `learning_rate`, `optimizer`,
  `lora_rank`, `lora_alpha`, bucketing, dtypes, sample settings,
  `resume_from_checkpoint`, ...) is read out of this dict. It also carries
  `_explicit_fields` (the route passes `request.model_fields_set`), which the
  sample-default resolver uses to tell a caller-supplied value from a Pydantic
  default.
- `run_name` (str, keyword-only): Training run identifier
- `base_model_path` (str, keyword-only): Path to base model
- `output_dir` (str, keyword-only): Output directory for checkpoints
- `dataset_path` (str, keyword-only): Deprecated, use `dataset_configs`
- `dataset_configs` (List[Dict], keyword-only): List of dataset configurations
- `sample_prompts` (list, keyword-only): Sample prompts
- `caption_processing` (Dict, keyword-only): Caption processing config from the
  database. Not written to the YAML — the trainer reads
  `Dataset.caption_processing` at training time.
- `**legacy_kwargs`: absorbs the old kwargs-style call. They are **merged into
  `p`, not ignored and not warned about**: with no `p`, `p = legacy_kwargs`;
  with both, `p = {**p, **legacy_kwargs}`, so a legacy kwarg overrides the same
  key in `p`. An old-shape call therefore still works.

Either `total_steps` or `epochs` must be present in the resulting dict, and not
both; otherwise `ValueError`.

**Returns**:
- `str`: YAML configuration string

**Example**:
```python
from core.training.training_config import TrainingConfigGenerator

yaml_config = TrainingConfigGenerator.generate_lora_config(
    {
        "epochs": 10,
        "batch_size": 4,
        "learning_rate": 1e-4,
        "lora_rank": 16,
        "enable_bucketing": True,
        "base_resolutions": [1024],
    },
    run_name="lora_training_001",
    base_model_path="models/sdxl_base.safetensors",
    output_dir="training/lora_001",
    dataset_configs=[{"path": "datasets/my_dataset"}],
)
```

#### The `network` block (adapter algebra)

`generate_lora_config` writes the run's adapter algebra into
`config.process[0].network`:

```yaml
network:
  type: lora            # "relora" after generate_relora_config rewrites it
  adapter_algorithm: lora   # lora | loha | lokr
  weight_decompose: false   # DoRA/DoHa/DoKr magnitude vector
  linear: 16                # from lora_rank
  linear_alpha: 16          # from lora_alpha
  lora_dtype: fp32
  adapter_config: {}        # algebra-specific options
```

Defaults live only in `backend/api/param_defaults.py` (`TRAINING_DEFAULTS`):
`adapter_algorithm: "lora"`, `weight_decompose: False`, `adapter_config: {}`,
`lora_rank: 16`, `lora_alpha: 16`, `lora_dtype: "fp32"`. A YAML written before
these keys existed — or any run that omits them — normalizes to ordinary LoRA
without weight decomposition (`TrainingAdapterSpec`, `adapters/base_adapter.py`),
and an ordinary-LoRA checkpoint stays byte-identical to what every architecture
already writes: `TrainingAdapterSpec.metadata()` emits the `sushi.adapter.*`
block only for a non-ordinary algebra.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `adapter_algorithm` | `"lora"` \| `"loha"` \| `"lokr"` | `"lora"` | The algebra the branch is built from. Any other value is refused by name. |
| `weight_decompose` | bool | `false` | Adds one `dora_scale` per target on top of the algebra (DoRA / DoHa / DoKr). |
| `adapter_config` | dict | `{}` | Algebra-specific options. **API-only — no UI control writes it.** |

**Which architecture may train which pair** is decided by
`TRAINABLE_ADAPTER_PAIRS` in `backend/core/adapters/capability.py` and by
nothing else. It is a *different table* from the generation one
(`ENABLED_ADAPTER_PAIRS`) in the same file: an architecture can load and
generate an algebra it cannot train. The per-architecture summary is the table
in `docs/guides/MODEL_FACTS.md` ("Adapter families per architecture"); the
subsystem's durable note is `docs/guides/LYCORIS_ADAPTER_DESIGN.md`.

`adapter_config` options, per algebra (`FRESH_BRANCH_OPTIONS` in
`core/adapters/layers.py`); an option the algebra does not have is refused by
name rather than ignored:

- `lora`: none.
- `loha`: `use_scalar` only — and a `use_scalar` layer **cannot be trained**
  (`validate_adapter_options` refuses it: the exporter folds `scalar` into the
  first factor and every reader forces `scalar := 1`, so resuming the saved
  file would rebuild a different layer). So LoHa has no usable option today.
- `lokr`: `factor` (Kronecker factorization applied to both dimensions,
  `-1` = auto) and `decompose_both` (stores `w1` low-rank as well, and requires
  `lora_rank > 0`); plus the same refused `use_scalar`.

**Refusals.** `_assert_adapter_algebra_contract` (`train_runner.py`) checks all
of these from the config, before the checkpoint loads;
`require_trainable_algebra` in `lora_trainer.py` is the backstop for a caller
that skipped the preflight. An ordinary-LoRA run is unaffected by all but the
first.

- An `adapter_config` key the algorithm does not accept — including a leftover
  `factor` on an ordinary LoRA run, which is validated even though nothing
  would read it.
- A non-ordinary algebra with `network.type != "lora"`: ReLoRA takes ordinary
  LoRA only, because its merge / reinitialize and optimizer reset are not
  defined for a Hadamard or Kronecker factorization, nor for a magnitude vector
  whose meaning depends on the base it was merged into.
- A pair the detected architecture's training row does not carry
  (`capability.require(..., AXIS_TRAINING)`), with that architecture's own
  reason.
- `blocks_to_swap > 0` with any non-ordinary algebra: the block offloader
  selects modules whose class name ends in `Linear`, and a LyCORIS branch's
  factors (and `dora_scale`) are bare parameters, so the branch is invisible to
  the swap. Set `blocks_to_swap: 0`, or train an ordinary LoRA.
- `weight_decompose` together with `fp8_base_dtype`: a decomposed branch reads
  the base weight's direction and norm every forward, and that setting
  quantizes the base before the adapter is injected.

#### `generate_full_finetune_config`

```python
@staticmethod
def generate_full_finetune_config(
    p: Optional[Dict[str, Any]] = None,
    *,
    run_name: str,
    base_model_path: str,
    output_dir: str,
    dataset_path: str = "",
    dataset_configs: Optional[List[Dict[str, Any]]] = None,
    sample_prompts: Optional[list] = None,
    caption_processing: Optional[Dict[str, Any]] = None,
    **legacy_kwargs: Any,
) -> str
```

Generate full fine-tuning configuration YAML (`network.type: full_finetune`).
Same call shape and same `legacy_kwargs` merge as `generate_lora_config`.
The optional `latent_refiner`, `latent_refiner_profile`, `latent_refiner_width`,
`latent_refiner_resize_policy`, `latent_refiner_training_mode` and `latent_refiner_lr_factor`
fields configure the experimental common target-grid branch. Width zero inherits the saved
width (or the preset on first attach); any positive integer overrides it. Expansion preserves the initial prediction within
floating-point tolerance; reduction requires `truncate`. Both require a stopped optimizer boundary,
reset branch moments only, migrate EMA and preserve the base schedule. Widths below the target
channel count restrict correction rank. Custom/resized artifacts require reader v2.
The initial Anima port and strict attach/resume boundary are defined in the
[local refiner contract](../../../docs/decisions/LOCAL_LATENT_REFINER_DESIGN.md).
`latent_refiner` defaults to `off`; off/detach removes an equipped optional branch
before optimizer creation. Full FT at an optimizer boundary retains base moments
and EMA while removing branch state. Explicit `inherit` retains the saved branch.
MOSS LoRA/ReLoRA/Control can explicitly inherit an equipped frozen refiner with
a resident floating, declared decoded-weight ConvRot or source-bound frozen FP8 DiT. Their
omitted refiner mode resolves to `base_only`;
explicit joint/refiner_only and attach/resize/removal refuse. LoRA/Control can
use conventional H2D-only Block Swap; ReLoRA can use conventional merge-refresh
with H2D-only disabled. Refiner and adapter leaves stay resident. Packed ConvRot storage stays frozen; optimized ConvRot modes
refuse this scope. Refiner input gradients remain active; branch parameters
are excluded from optimizer/EMA ownership. Adapter/Control exports bind the
source refiner manifest and exact weights for normal resume and generation.
Stream policy and source binding also enter the pending-gradient runtime recipe.
See [streamed acceptance](../../../docs/audits/MOSS_IMAGE_STREAMED_FROZEN_REFINER_2026_10.md).
See [floating acceptance](../../../docs/audits/MOSS_IMAGE_FROZEN_REFINER_ADAPTER_2026_10.md)
and [packed acceptance](../../../docs/audits/MOSS_IMAGE_PACKED_FROZEN_REFINER_2026_10.md).
FP8 inherits the existing source/function hashes and exact code/scale/bias checks;
refiner weights stay floating. LoRA/Control can preserve a saved FP8 Full source
without requesting another conversion. Partial ReLoRA keeps its existing scope
policy: explicit FP8 requests quantize frozen complements, while a fresh request
without FP8 may expand the saved source into floating merge owners. See
[FP8 acceptance](../../../docs/audits/MOSS_IMAGE_FP8_FROZEN_REFINER_2026_10.md). Decoder-only
adapter rebind migrates its frozen-refiner manifest binding after validating the
source and exact refiner weights. It retains adapter tensor bytes and requires
new-run initialization; optimizer/runtime state and ReLoRA companions are not
carried. See [migration acceptance](../../../docs/audits/MOSS_IMAGE_FROZEN_REFINER_REBIND_2026_10.md).
`vae_swap_token_policy` defaults to `preserve_nd`: the diffusion state keeps the
replacement codec's native channels and W/H compression, while hidden parent
tokens retain source N and D. `target_native` omits hidden-grid lifting;
existing artifacts restore their saved policy. Parent U-Net presets use their
coarse path immediately; pooling independent tokens is approximate.
See the [shared contract](../../../docs/guides/VAE_SWAP_SOURCE_GRID.md).
`vae_swap_channel_policy` independently selects `auto`, `target` or `legacy`.
Fresh paired swaps use exactly the replacement codec's channels under auto or
target on every declared image/video/audio codec port. Anima folds spatial
coefficients into its native readout; other ports rotate native IO into a shared
channel basis with same-width spatial/temporal corrections. Existing prediction
and noise contracts remain; this setting alone does not remove output R.
Decreasing channels or changing patch geometry permits approximate initialization.
Existing saved layouts are restored
without implicit conversion. For target-channel Anima, `vae_swap_io_lr_factor`
multiplies complete native IO and spatial halos, while `vae_swap_bridge_lr_factor`
multiplies bias/noise corrections. For legacy full passthrough only fresh IO
coordinates receive the IO factor. See the
[target-channel contract](../../../docs/decisions/VAE_SWAP_TARGET_CHANNEL_IO.md).
Saved native clean heads (`output_prediction: sample_v1`) train on target
`x_clean` MSE directly. Their normal model/sampling interface still returns
physical velocity via `(x_t-q)/sigma`; training samples restore the same saved
contract. Prediction behavior is intrinsic to the checkpoint and does not
require a separate request parameter.
Differences in what it writes:

- `learning_rate` default `1e-6` (vs `1e-4` for LoRA)
- `train_text_encoder` default from
  `param_defaults.resolve_full_finetune_train_text_encoder`
- `max_step_saves_to_keep` default 3
- `noise_process` default `"add_noise"`, `strict_validation` default `True`
- Component LRs emitted only if not None (LoRA always emits them)
- Bucketing emitted only if `enable_bucketing`

**Returns**:
- `str`: YAML configuration string

**Example**:
```python
yaml_config = TrainingConfigGenerator.generate_full_finetune_config(
    {
        "epochs": 5,
        "batch_size": 2,
        "learning_rate": 1e-6,
        "train_unet": True,
        "train_text_encoder": True,
    },
    run_name="full_finetune_001",
    base_model_path="models/sdxl_base.safetensors",
    output_dir="training/full_001",
    dataset_configs=[{"path": "datasets/my_dataset"}],
)
```

#### `generate_relora_config`, `generate_controlnet_config`, `generate_vae_config`

Same call shape as `generate_lora_config` (`p` positional, the same seven
keyword-only arguments, the same `legacy_kwargs` merge). `generate_relora_config`
builds the LoRA config and rewrites `network.type` to `relora`;
`generate_controlnet_config` hardcodes ControlNet-only training;
`generate_vae_config` writes `network.type: vae_decoder` with no `sample`
section — see `docs/guides/VAE_TRAINING.md` and each method's docstring in
`training_config.py`.

#### `save_config`

```python
@staticmethod
def save_config(config_yaml: str, output_path: str) -> None
```

Save YAML configuration to file.

**Parameters**:
- `config_yaml` (str): YAML configuration string
- `output_path` (str): Path to save the config file

**Example**:
```python
TrainingConfigGenerator.save_config(yaml_config, "training/config.yaml")
```

---

## Utility Functions

**File**: `training_utils.py`

### `get_training_base_dir`

```python
def get_training_base_dir() -> str
```

Get the base training directory from user settings.

**Returns**:
- `str`: Base training directory path (default: "training")

**Behavior**:
- Queries `UserSettings.training_dir` from database
- Falls back to `"training"` if not configured

**Example**:
```python
from core.training.training_utils import get_training_base_dir

training_dir = get_training_base_dir()
# Returns: "training" or user-configured path
```

---

## BaseTrainer

**File**: `base_trainer.py`

Abstract base class for all trainers (LoRA, Full Parameter).

### Constructor

`BaseTrainer.__init__` takes **45 keyword parameters** (plus `self`); only
`model_path` and `output_dir` are required. They are not reproduced here — read
the signature in `base_trainer.py` (`def __init__` on `BaseTrainer`), which
carries the per-argument docstring, and
`backend/core/training/TRAINING_PARAMS_GUIDE.md` for what the YAML keys behind
them mean. Defaults visible to the API come from
`backend/api/param_defaults.py` (`TRAINING_DEFAULTS`), the single source of
truth for them; the literal defaults in this signature are the in-process
fallbacks and are not restated in this document.

Grouped by concern:

| Concern | Parameters |
|---|---|
| Model and run identity | `model_path`, `output_dir`, `run_name`, `run_id` (DB run id for metrics logging), `resume_from_checkpoint`, `train_config` |
| Precision | `weight_dtype`, `training_dtype`, `output_dtype`, `vae_dtype`, `mixed_precision` |
| Learning rates | `learning_rate`, `unet_lr`, `text_encoder_lr`, `text_encoder_1_lr`, `text_encoder_2_lr`, `image_encoder_lr` (each falls back to `learning_rate`, and the numbered text-encoder rates fall back to `text_encoder_lr` first) |
| Optimizer options | `num_optimizer_groups`, `optimizer_cautious`, `optimizer_beta1`, `optimizer_beta2`, `optimizer_epsilon`, `optimizer_weight_decay`, `optimizer_schedule_free`, `optimizer_warmup_steps`, `optimizer_schedule_free_r`, `optimizer_schedule_free_weight_lr_power`, `optimizer_use_radam`, `optimizer_stochastic_rounding`. There is no `optimizer_is_paged`: paging is selected by the optimizer type name (`paged_adamw`, `paged_adamw8bit`, `paged_lion8bit`). The Schedule-Free and stochastic-rounding options apply to the ring-buffer optimizers only (`optimizers/RINGBUFFER_OPTIMIZERS.md`) |
| Memory | `blocks_to_swap`, `use_pinned_memory` (`backend/core/memory_management/BLOCK_SWAP.md`), `activation_dispatch_enable`, `activation_dispatch_allow_batch_reduction`, `activation_dispatch_margin_gb`, `activation_dispatch_seed_coef`, `activation_dispatch_residual_frac`, `activation_dispatch_threshold_mb`, `activation_offload_transfer_mode`, `activation_offload_pinned_budget_mb` |
| Attention | `attention_backend`, `attention_impl`, `use_flash_attention` (deprecated compat boolean; re-derived as `attention_backend != 'native'` when a backend is set) |
| Loss | `min_snr_gamma`, `reconstruction_loss_weight` |
| Prompt chunking (SD/SDXL long prompts) | `prompt_chunking_mode`, `max_prompt_chunks` |
| Device and debug | `device`, `debug_vram` |

Everything else an architecture needs is read out of the `train_config` dict
stored as `self.config`, not from a dedicated parameter. For example:

- `audio_loss_weight` (float, via `train_config`): MiniMax-H3 only — weight of the
  audio half of its joint objective, `loss = video_mean + audio_loss_weight *
  audio_mean` with each modality's velocity MSE averaged over tokens, channels and
  samples before weighting (default: 1.0, from `TRAINING_DEFAULTS`). `0.0` trains on
  the video half only. Every other architecture leaves it unread.

**Video datasets and `latent_encoding_mode`**: a cached video-clip latent is keyed by
its WINDOW (`compute_clip_hash`), so `pre_encoded_cache` encodes and then reuses ONE
fixed (centred) window per video for the whole run — it gives no temporal augmentation.
`swap_onthefly` and `onthefly_gpu` sample a fresh random window each time a clip is
encoded. This is inherent to addressing a disk cache by window, not a limitation of a
particular architecture.

**Important Notes**:
- This is an **abstract class** - use `LoRATrainer` or `FullParameterTrainer` instead
- Detects the model type and dispatches to the matching architecture handler
  (`backend/core/training/arch/__init__.py`, `ARCH_REGISTRY`)
- Loads model components separately (VAE, U-Net/Transformer, Text Encoders, Scheduler)

### Instance Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `model_path` | str | Path to base model |
| `output_dir` | Path | Output directory |
| `run_name` | str | Training run name |
| `learning_rate` | float | Base learning rate |
| `device` | torch.device | Training device |
| `unet_lr` | float | U-Net learning rate |
| `text_encoder_lr` | float | Text encoder learning rate |
| `weight_dtype` | torch.dtype | Model weight dtype |
| `training_dtype` | torch.dtype | Training dtype |
| `output_dtype` | torch.dtype | Output dtype |
| `vae_dtype` | torch.dtype | VAE dtype |
| `mixed_precision` | bool | Mixed precision enabled |
| `debug_vram` | bool | VRAM debugging enabled |
| `use_flash_attention` | bool | Flash Attention enabled |
| `min_snr_gamma` | float | Min-SNR gamma value |
| `audio_loss_weight` | float | MiniMax-H3 joint video+audio objective weight |
| `is_zimage` | bool | True if Z-Image model |
| `is_minimax_h3` | bool | True if MiniMax-H3 model (LoRA only; full FT is refused) |
| `is_sdxl` | bool | True if SDXL model |
| `vae` | AutoencoderKL | VAE model |
| `unet` | UNet2DConditionModel \| None | U-Net (SD1.5/SDXL only) |
| `transformer` | BatchedZImageWrapper \| None | Transformer (Z-Image only) |
| `text_encoder` | CLIPTextModel | Text encoder (CLIP-L) |
| `text_encoder_2` | CLIPTextModelWithProjection \| None | Text encoder 2 (SDXL only) |
| `tokenizer` | CLIPTokenizer | Tokenizer |
| `tokenizer_2` | CLIPTokenizer \| None | Tokenizer 2 (SDXL only) |
| `noise_scheduler` | DDPMScheduler | Noise scheduler |
| `writer` | SummaryWriter | TensorBoard writer |

### Abstract Methods

Subclasses must implement:

```python
@abstractmethod
def setup_trainable_parameters(self) -> List[Dict[str, Any]]:
    """Setup trainable parameters; returns optimizer parameter groups."""

@abstractmethod
def save_checkpoint(self, step: int, epoch: int):
    """Save checkpoint (LoRA weights, full model, etc.)"""

@abstractmethod
def load_checkpoint(self, checkpoint_path: str) -> int:
    """Load a checkpoint; returns the step to resume from."""
```

### Public Methods

#### `train`

Main training loop. It takes **64 parameters** (plus `self`); only `datasets` is
required. As with the constructor, read the signature in `base_trainer.py`
(`def train` on `BaseTrainer`) rather than a copy here. All 25 sampling
parameters default from `_TRAINING_DEFAULTS`, i.e.
`TRAINING_DEFAULTS` in `backend/api/param_defaults.py`.

Grouped by concern:

| Concern | Parameters |
|---|---|
| Data and length | `datasets` (list of dataset objects from the database), `num_epochs`, `total_steps` (when set, overrides `num_epochs`), `batch_size` |
| Checkpointing | `save_every_n_steps`, `max_step_saves_to_keep`, `max_optimizer_saves_to_keep`, `resume_from_checkpoint` |
| Sampling during training | `sample_every_n_steps`, `sample_prompts` (`Optional[List[Dict[str, str]]]` — entries are `{positive, negative, condition_image_path?}`), `sample_guidance_scale`, `sample_steps`, `sample_width`, `sample_height`, `sample_seed`, `sample_sampler`, `sample_schedule_type`, the `sample_cfg_schedule_*` and `sample_dynamic_threshold_*` group, the `sample_nag_*` group, and `sensenova_sample_timestep_shift` / `sensenova_sample_img_cfg_scale` / `sensenova_sample_cfg_norm` |
| Optimization | `optimizer_type`, `lr_scheduler_type`, `gradient_accumulation_steps`, `max_grad_norm`, `timestep_sampling_config`, `multi_noise_timesteps`, `multi_noise_mode`, `trajectory_blend_alpha`, `priority_training` |
| Bucketing | `enable_bucketing`, `base_resolutions`, `bucket_strategy` (`"resize"`, `"crop"`, `"random_crop"`), `multi_resolution_mode` (`"max"`, `"random"`) |
| Encoding residency | `text_encoding_mode`, `text_encoding_swap_interval`, `text_encoding_prefetch_depth`, `latent_encoding_mode`, `latent_encoding_swap_interval`, `force_recache` (still accepted, but no config reaches it any more: it is always `False`, and rebuilding a cache is `DELETE /datasets/{id}/latent-cache` — see `openapi.yaml`) |
| Reference / vision encoder | `use_reference_images`, `train_vision_encoder`, `vision_encoder_path`, `vision_encoder_lr`, `gradient_routing_ve` |
| Callbacks and instrumentation | `progress_callback`, `update_total_steps_callback`, `run_id`, `debug_latents`, `debug_latents_every`, `param_tracking`, `param_tracking_interval` |

MNT reuses one assembled batch for `multi_noise_timesteps` sequential training
passes. `multi_noise_mode` accepts `independent`, `shared`, `trajectory`, and
`antithetic`; see `docs/guides/MNT_MODES.md` for their noise-coupling contract.

`0` means "never" for every optional periodic action. `gradient_accumulation_steps`
is not optional, so `0` folds to `1` rather than disabling the optimizer step.

Successful LoRA/full-parameter completion writes weights, training state and
`<run_name>_step_<step>_optimizer.pt`, even between periodic-save intervals.
A same-step periodic save is reused only after all bundle stages succeeded;
an optimizer/state/EMA write failure requires a final retry. A final save
failure fails the run instead of reporting completion. Optimizer retention
protects the current saved step and is independent of weight retention.
To extend a completed run, increase its epoch/step target and resume from the
latest checkpoint in the same output directory. Keep the matching optimizer
and state sidecars; changing optimizer/parameter layout can require remapping
or fresh state and is reported separately in the resume log.

`text_encoding_mode` (Z-Image and other swap-capable architectures) accepts
`"swap_onthefly"` (swap text encoder and transformer, encode on the fly),
`"pre_encoded_cache"` (disk cache), and `"onthefly_gpu"` (encode on GPU without
a cache).

For a running SenseNova SDXL Chimera run, the versioned API can queue a
per-timestep CFG diagnostic with
`POST /api/v1/training/runs/{run_id}/cfg-probe`. It uses the ordinary configured
training sample without overrides, stalls training only while that sample is
rendered, and publishes scalar-only results through
`GET /api/v1/training/runs/{run_id}/cfg-probe-queue`. Prompt text and tensor
payloads are not part of either response. The diagnostic requires configured
sample CFG greater than 1 and shares the bounded on-demand sample queue.

### Training monitor media delivery

The Samples and Debug Latents panels poll only while their tab is visible and
use `since_step` to fetch newly appended metadata. Sample listings return both
an immutable original URL and a `preview_path`; the panel requests cached WebP
previews at 256 px while seeking and 512 px after the selection settles. Only
the fullscreen viewer loads the original WebP or PNG.

`sample_image_format` selects `webp` (the existing quality80 encoder, default)
or lossless `png` for saved still-image samples. The YAML key is
`sample.image_format`; `BaseTrainer.train` accepts `sample_image_format`.
It covers scheduled, on-demand and step-0 images, including Ming's RGBA groups.
The live sample settings can change it for future images without restarting a
run. Video/audio containers and the panel's sized WebP previews are unaffected.

Debug visualization metadata is requested with `include_images=false`. Its
`image_urls` manifest exposes each target/noisy/predicted/reference layer as a
separate sized WebP, so opening one debug step no longer embeds every layer as
base64 in a JSON response. Versioned URLs and ETags make both media paths safe
for browser caching; the legacy base64 response remains available to older
clients through `include_images=true`.

**Example**:
```python
trainer = LoRATrainer(
    model_path="models/sdxl_base.safetensors",
    output_dir="training/lora_001",
    learning_rate=1e-4
)

trainer.train(
    datasets=training_datasets,
    num_epochs=10,
    batch_size=4,
    enable_bucketing=True,
    base_resolutions=[1024],
    optimizer_type="adamw8bit"
)
```

---

## Common Usage Patterns

### Pattern 1: Basic LoRA Training with Latent Caching

```python
from core.training.lora_trainer import LoRATrainer
from core.training.latent_cache import LatentCache
from database import get_db
from database.models import Dataset

# Load datasets from database
db = next(get_db())
datasets = db.query(Dataset).filter(Dataset.id.in_([1, 2, 3])).all()

# Create trainer
trainer = LoRATrainer(
    model_path="models/sdxl_base.safetensors",
    output_dir="training/lora_001",
    learning_rate=1e-4,
    lora_rank=16,
    lora_alpha=16
)

# Train (latent caching is handled automatically)
trainer.train(
    datasets=datasets,
    num_epochs=10,
    batch_size=4,
    enable_bucketing=True,
    base_resolutions=[1024],
    optimizer_type="adamw8bit"
)
```

### Pattern 2: Manual Latent Cache Validation

```python
from core.training.latent_cache import LatentCache

cache = LatentCache(dataset_unique_id="a1b2c3d4-...")

# Check if cache is valid
dtype_str = str(trainer.training_dtype)  # 'torch.bfloat16'
if cache.is_valid("models/sdxl_base.safetensors", "sdxl", dtype_str,
                  vae_latent_hash=module_latent_hash(vae)):
    print("Cache is valid, reusing...")
else:
    print("Cache invalid, regenerating...")

    # Validate cache format
    expected_channels = 4  # SD/SDXL
    if not cache.validate_cache_format(expected_channels=expected_channels):
        print("Cache format validation failed!")
```

### Pattern 3: Bucketing with Multiple Resolutions

```python
from core.training.bucketing import BucketManager

bucket_manager = BucketManager(
    base_resolutions=[512, 768, 1024],
    divisibility=8,
    strategy="resize",
    multi_resolution_mode="max"
)

# Assign images to buckets
for image_path, width, height, caption in image_data:
    bucket, image_info = bucket_manager.assign_image_to_bucket(
        image_path=image_path,
        width=width,
        height=height,
        caption=caption,
        dataset_unique_id=dataset.unique_id
    )

# Build batches
batches = bucket_manager.build_batch_indices(batch_size=4)
```

### Pattern 4: Tag Group-Based Caption Processing

```python
from core.training.tag_group_utils import get_tag_group_manager

tag_manager = get_tag_group_manager()

# Categorize tags
tags = ["example_character_a", "long hair", "masterpiece", "example_work"]
categorized = tag_manager.categorize_tags(tags)

# Shuffle General tags while keeping first token and excluding person count
tokens = ["1girl", "example_character_a", "long hair", "red bow", "example_work"]
shuffled = tag_manager.shuffle_by_groups(
    tokens=tokens,
    groups_to_shuffle=["General"],
    keep_first_n=1,
    exclude_person_count=True
)
```

---

## Error Handling

### Common Errors and Solutions

#### Error: `LatentCache` has no attribute `exists()`

**Problem**: Calling non-existent method `cache.exists()`.

**Solution**: Use `cache.is_valid()` instead, which checks both existence and validity.

```python
# ❌ Wrong
if cache.exists():
    ...

# ✅ Correct
dtype_str = str(training_dtype).replace('torch.', '')
if cache.is_valid(model_path, model_type, dtype_str):
    ...
```

#### Error: `BucketManager` unexpected keyword argument `min_resolution`

**Problem**: Passing `min_resolution`, `max_resolution`, `step_resolution` instead of `base_resolutions`.

**Solution**: Pass `base_resolutions` as a list.

```python
# ❌ Wrong
bucket_manager = BucketManager(
    min_resolution=512,
    max_resolution=1024,
    step_resolution=256
)

# ✅ Correct
bucket_manager = BucketManager(
    base_resolutions=[512, 768, 1024]
)
```

---

## Version History

- **2026-09-04**: Re-verified `BaseTrainer` against the code
  - `BaseTrainer.__init__` (45 parameters) and `BaseTrainer.train` (64) are now
    documented as grouped summaries pointing at the signatures, not as copies
  - Removed `sample_prompt: str`, which does not exist; the real parameter is
    `sample_prompts: Optional[List[Dict[str, str]]]`
  - Corrected the abstract-method block (`setup_trainable_parameters` returns
    parameter groups; `load_checkpoint` was missing)
  - Added `VideoBucketManager`
- **2025-12-15**: Updated to match current implementation
  - Added `LatentCache.has_latent()` method documentation
  - Removed obsolete error handling for `has_latent()` (method now exists)
  - Confirmed `BaseTrainer.train()` signature matches implementation
  - Bucketing is now automatically applied before latent cache generation
- **2025-12-15**: Initial comprehensive API reference created
  - Covers all classes, methods, and functions in `backend/core/training/`
  - Includes usage patterns and error handling guide

---

## Related Documentation

- [MODEL_ARCHITECTURES.md](MODEL_ARCHITECTURES.md) - Model architecture specifications (SD1.5, SDXL, Z-Image)
- [../../../AGENTS.md](../../../AGENTS.md) - Task router and development guidelines


### Concept exposure timestep coverage

`GET /api/v1/training/runs/{run_id}/concept-exposure` reads the trainer's atomic
snapshot only; it never calls the training process. Each row now includes
`timestep_counts`, `timestep_recorded_passes`, and `timestep_unknown_passes`,
with shared `timestep_bin_edges`. The fixed 36-bin geometry uses 0.05 intervals
through 0.8 and 0.01 intervals above 0.8. The axis is always 0=clean, 1=noisy;
t1 architectures are inverted. For Qwen, the histogram records the BF16 or
other configured training dtype's actual sigma rather than the pre-cast draw.
Repeated images and successful MNT backwards count separately; skipped
backwards do not count. Text-only steps and old checkpoint passes without
recorded timesteps remain unknown. Unknown counts are not reconstructed from
the configured probability distribution.

Checkpoint state preserves counts and histograms. Version 1 snapshots/checkpoints
load with their existing total counts and unknown timestep coverage; version 2
adds the histogram. Invalid/incompatible histogram geometry is rejected on resume.
Background items without tracked groups do not incur a timestep read. Target
items are accumulated after backward's existing synchronization, and JSON is
published through the existing asynchronous writer every 25 completed passes.
No history proportional to the number of training steps is retained.

The monitor renders one 24px histogram per row, left=clean/right=noisy,
with marks at 0.8/0.95 and a separate recorded-pass count beside the cumulative
total. Heights use passes per unit timestep width on a shared linear scale
across visible rows, so colored area is proportional to recorded passes even
with unequal bin widths. Color shows mean per-image loss on a shared linear
scale across visible rows (blue=low, orange=high). Greater sample standard
deviation reduces saturation toward a pale color; its scale is also shared
across visible rows. Gray area represents passes without loss, and stripes
mark loss with unavailable standard deviation. Bins are not interpolated.
Hover intervals for exact counts and mean
passes per image; focus/hover the chart for coverage, unknown passes, and the
total above 0.95. Row means do not guarantee that every target image saw that
noise range.

Version 3 snapshots/checkpoint state add `timestep_loss_sums` and
`timestep_loss_counts`, each with 36 entries per recorded group. Versions 1/2
resume without inventing historical losses: old exposure counts remain intact,
and only finite, nonnegative losses with known timesteps enter the loss mean.
The API returns `timestep_loss_counts`, nullable `timestep_loss_means`, recorded
and unknown loss coverage, and `timestep_loss_metric`.

Version 4 adds independent `timestep_loss_variance_counts`,
`timestep_loss_variance_means`, and `timestep_loss_m2` arrays. Welford updates
accumulate the centered sum of squared deviations, including repeated passes,
without retaining observations. Versions 1/2/3 retain their cumulative counts
and loss means but start a new variance cohort; historical mean-only losses
are never treated as having zero variance. The API exposes cohort counts and
means alongside `timestep_loss_stddevs` (sample standard deviation,
`sqrt(M2/(n-1))`, null for n<2). Hover text identifies the cohort separately
from the cumulative loss mean. Unknown variance does not imply low variance.

The initial metric `qwen_prediction_reconstruction_v1` records Qwen's per-image
prediction/reconstruction objective, including guidance blend/selection and
reconstruction weighting, before gradient-accumulation/micro-batch scaling.
Auxiliary losses are excluded. Partition cores accumulate with token-area
weights into one value per logical image. Successful micro-chunks preserve
image order; failed OOM attempts are discarded before retry, and skipped
batches add no exposure. Other architectures leave loss coverage unknown.
Only detached batch-size vectors are read after existing backward synchronization;
the monitor continues reading the asynchronous snapshot without trainer RPC.
Loss values describe the training objective, not character-generation quality,
and depend on timestep and the objective settings used when observed.

Storage grows with recorded groups, not iterations. A filled-bin JSON estimate
using the current 398 groups, 36 float sums and 36 integer counts per group
(representative sums `123.4567890123456`, counts `100`) adds 364,269 bytes
(356 KiB) to the monitor snapshot and 604,685 bytes (591 KiB) to each indented
checkpoint state. At 10,000 groups this is about 8.73 MiB / 14.49 MiB;
retained checkpoints multiply the state increment. Actual size depends on
number lengths and groups with recorded loss; these are estimates, not caps.
For the same 398 groups, filled variance arrays (counts `100`, means
`1.234567890123456`, M2 `123.4567890123456`) add a further approximately
632 KiB to the snapshot / 984 KiB per checkpoint state. Separate cohort count
and mean are necessary to resume mean-only history correctly; all storage
still scales with groups rather than training iterations.


The concept-exposure endpoint also accepts `q` (maximum 256 characters), a
literal partial name/key search. Matching ignores case and treats underscores
as spaces. It filters all groups before applying `order` and `limit`, returns
`matched_groups` alongside the unfiltered `total_groups`, and does not treat
regex or wildcard syntax specially. Search reads the existing snapshot only;
no trainer RPC, CUDA work, or training locks are used. The monitor debounces
input by 350ms, aborts superseded requests, and prevents overlapping polls.
The existing five-second polling interval is unchanged.


### MOSS-Image

LoRA/Full use the native packed BCHW flow path. `moss_image_max_sequence_length`
(SSOT default4096, range1–4096) controls captions/nulls/previews. `train_adapter`
and `adapter_lr` independently select the native caption bridge. Packed Full
requires `full_finetune_dequantize_int8_base=true`. Residual U-Net uses the common
`dit_rewiring_mode/spec`; output-preserving LoRA carries structural gate weights.
Native-codec parent-token grids are supported for Full training, including packed-base
materialization, previews, strict saved topology and continuation. Parent profiles
allow LoRA/ReLoRA/Control to inherit equipped frozen IO, including saved aligned codecs. Parent LoRA continuation additionally checks the frozen
base hash; inference may transfer to another weight set with the same recipe.
FP32 native/equipped-parent ReLoRA supports post-merge continuation with the matching
`.moss-resume` companion plus optimizer/state files. The companion stores exact
merged FP32 target weights and live factors, so its disk/host-memory cost can
approach the trained DiT size. Packed merges remain refused. Native Control uses controlnet_type=lllite with
prepared paired RGB, resize bucketing, crop augmentation off and on-the-fly
latents. It supports native previews and exact same-base continuation; SD formats,
outpaint conditioning and topology edits are refused. Control may inherit an
equipped residual or parent-token U-Net checkpoint without edits; saved artifacts require the same
topology during generation, initialization and resume. Detailed acceptance: `docs/audits/MOSS_IMAGE_PUBLIC_TRAINING_2026_10.md`.


MOSS `dit_gradient_checkpointing_blocks` uses the first N native joint blocks.
Null resolves to the actual depth; zero leaves joint blocks uncheckpointed.
The global checkpoint switch takes precedence. Validation reads native depth
before loading weights, and the same count applies to residual teacher replay
and parent grids. Partition checkpoint controls remain unsupported.

MOSS paired VAE swap requires Full training with the DiT selected and a native
unequipped base; packed bases additionally require explicit materialization.
Shared calibration and preserve-N/D parent IO run before optimization. Full
artifacts save the calibrated bridge, learned parent weights and target codec
identity together; `bundle_vae` controls target-codec embedding versus a checked
locator. Restoration and previews do not require the old native VAE directory.
Legacy zero and swapping an already equipped base are refused. Existing aligned
Full artifacts can be reused for Full/LoRA/ReLoRA/Control; codec-bound Control
uses `moss-image-control-codec-v1`. Native Full export also honors `bundle_vae`: embedded FP32 FLUX.2 weights and BN
statistics restore without the old VAE directory, including sharded artifacts.
Full training from a bundled native checkpoint requires `bundle_vae=true` to
retain its codec. Production metadata retains the saved codec identity. Text encoders remain
external. Official-weight swap quality is unaccepted.


MOSS training block swap is available through `blocks_to_swap`,
`use_pinned_memory` and `block_swap_ring_size`, including Control YAML. The
count must be below native depth (official weights:0-41); nonzero swap requires
CUDA, gradient checkpointing, a fused-backward optimizer and GAS1. Swapped tails
always checkpoint even if `dit_gradient_checkpointing_blocks=0`; the configured
prefix still controls resident layers. Native, parent-token, plain residual and
learned hybrid U-Net grids support Full/LoRA/Control; native/parent FP32 ReLoRA is verified.
Gated teacher replay, compressed-skip encoder replay, EMA, H2D-only mode and optimizer groups remain refused.


MOSS dense `attention_backend` supports native/Flash/TQ through the common
conduit for caption-refinement and joint blocks, including U-Net and checkpoint
replay. Sage has no backward and SLA requires a different structure; both fail
MOSS preflight. Eligible kernel failures raise during training. Generation uses
the existing `attention_type`, supports Sage inference, and records actual
backend execution/fallback through the shared gallery metadata. The external
Qwen encoder retains Transformers SDPA. See `docs/audits/MOSS_IMAGE_ATTENTION_2026_10.md`
for measured CUDA dtype/topology coverage and remaining quality acceptance.


MOSS `hybrid_unet_ssdit` supports fixed-width learned convolutions, boundary
corrections/full-rank fusion and compressed skips on native and parent grids.
The existing hybrid builder can retain the exact base topology with default
modules. New final projections start at zero. Full and LoRA training own all
selected structural parameters; LoRA artifacts carry the complete
`rewiring_modules` payload. Parent LoRA and Control inherit an equipped checkpoint
without topology edits. Structural adapters require strength1 with no step
modulation. Shared GPU/CPU/recomputed skip storage and global module checkpointing
are supported; joint-block checkpoint prefix semantics are retained. Hybrid
training Block Swap supports GPU/CPU saved skips with resident corrections, CUDA,
checkpointing, a fused-backward optimizer and GAS1. Recomputed skips and gated
teacher replay remain refused with streaming. Hybrid ReLoRA and native-teacher
fitting remain refused/unconnected; inherited hybrid ReLoRA is rejected before
loading its weights. Generation block swap supports hybrid grids with correction modules
resident. See `docs/audits/MOSS_IMAGE_HYBRID_2026_10.md`.


MOSS generation and previews support Euler, stochastic Euler, Heun, DPM++ 2M,
DPM++ SDE and UniPC on native/uniform, Karras-rho7 or exponential grids snapped
to its training times. Standard Euler/uniform preserves the original path. The
legacy preview `sgm_uniform` spelling aliases native uniform; no API default
changes. Public sampler discovery and `training_sample_choices` serve the
implemented registry; unknown choices are refused when previews are armed.
Generation uses separate initial/ancestral per-image generators. Previews derive
a separate ancestral generator from their sample seed and restore exposure RNG.
`moss_image_actual.sampling` and preview `moss_image_sampling_actual` retain
effective grids/steps, solver class and model-forward counts. Heun correctors
share each logical step's LoRA/Control/skip-guidance settings and preserve masks
at the intermediate stage. Alpha-zero startup guards retain finite DPM/UniPC
history. See `docs/audits/MOSS_IMAGE_SAMPLING_2026_10.md`.


MOSS LoRA runs also accept `adapter_algorithm: loha` or `lokr`. Both use the
shared algebra codec, optimizer/resume machinery and generation loader on
floating or frozen ConvRot bases. LoKr `adapter_config.factor` and
`decompose_both` preserve their factor geometry across save/reload/resume.
`use_scalar=true` and DoHa/DoKr remain refused; DoRA requires a floating base. DiT/caption-bridge
selection and independent learning rates apply to each additive family.
MOSS mutable block swap carries bare factors; the public capability flag
`training_block_swap_bare_parameters` drives the training UI. This does not lift
GAS1/checkpointing/fused-backward or structural replay restrictions. ReLoRA,
Control and Full retain their own methods; extended algorithms require a LoRA
run. See `docs/audits/MOSS_IMAGE_LYCORIS_2026_10.md`.


MOSS ordinary-LoRA runs may set `weight_decompose=true` for dense DoRA.
The configured base artifact must be floating: packed ConvRot is rejected before
component loading, while a floating Full checkpoint is eligible. Generation's
shared layer check rejects decomposed adapters on quantized target layers.
DoHa/DoKr, ReLoRA decomposition and extended Full/Control settings remain refused.
DoRA uses the same DiT/caption-bridge ownership, structural payloads, isolated
previews, continuation and mutable swap restrictions. The loader retains saved
factor/magnitude precision. Official-size acceptance materialized the packed SFT
source in memory only; it saved an adapter, not floating source weights, and does
not imply quantized-target DoRA or dataset convergence. See
`docs/audits/MOSS_IMAGE_DORA_2026_10.md`.


MOSS generation and training previews also accept the existing seven detailed CFG
controls (`sample_` prefix for training): schedule type/start/end/power,
SNR-rescale alpha and threshold percentile/minimum magnitude. Curves use native
sigma with sigma_max=1, including partial starts and Heun correctors. SNR
adaptation uses independent FP64 per-image conditional-delta/null norms; zero
null norms fall back to the configured start value. Thresholding clamps the
final FP32 flow velocity after CFG/SLG, including CFG1, without dividing it.
Receipts retain normalized options and actual per-stage sigma/scales/SNR.
Constant/zero-threshold defaults retain native output. The separate NAG contract is below.
See `docs/audits/MOSS_IMAGE_GUIDANCE_2026_10.md`.


MOSS generation and previews now consume all six existing NAG settings
(`sample_` prefix for training). NAG modifies only joint image attention in
positive and SLG calls; CFG null predictions retain native behavior. Empty
NAG-negative text falls back to the CFG negative prompt, including the empty
caption. Disabled NAG, scale1 and alpha0 retain the native path exactly.
`nag_sigma_end` uses noise/signal sigma, derived from the native flow state:
sigma_noise=sigma_flow/(1-sigma_flow). Thus the native cutoff is end/(1+end);
default3 maps to0.75 and zero keeps all stages active. Heun uses the actual
predictor/corrector sigma. Receipts retain normalized NAG options, native cutoff,
per-stage activation and paired Transformer call counts. The six controls are
validated in public requests, direct YAML preparation and preview execution.
NAG is an inference/preview mechanism, not a train-step loss. Tiny CUDA and
streaming/resume are verified; official quality remains bounded. See `docs/audits/MOSS_IMAGE_NAG_2026_10.md`.


MOSS consumes all six `crop_decode_loss_*` controls on LoRA, Full, conditional
ReLoRA and native Control training, including inherited parent/hybrid U-Net and
saved swapped-codec paths. Metrics are `mse`, `l1`, `lpips` and `ycbcr_dc`.
The outer model 2x2 packing is undone before whole-grid codec denormalization;
margin/output sizes refer to raw target-codec cells. Decoding is FP32 with frozen
VAE weights but retains gradients to the model, even at reconstruction weight0.
The decoder may remain on the training device. Empty/`none` SNR endpoints are
open; nonempty bounds must be finite, nonnegative and ordered. Disabled or
zero-weight crop loss preserves the native loss; an empty selected band does
not decode. No API defaults changed. Independent objective/gradient oracles,
API CRUD/YAML, continuation and CUDA streaming are verified; two official SFT
512px LoRA updates establish execution, not convergence. See
`docs/audits/MOSS_IMAGE_CROP_DECODE_2026_10.md`. Latent diagnostics remain refused.


MOSS also consumes the eight existing latent regularization controls.
`regularization_type` accepts null/`none`, `snr`, `energy`, or `both`. Only
selected terms are constructed; zero weight bypasses the term. Weights are
finite/nonnegative, adaptive/normalization flags are booleans, SNR modes are
`relu`/`abs`, and Energy modes are `abs`/`under`. Defaults come from
`param_defaults.py`; restoring nonzero default weights alone never enables a
term. Direct trainers and LoRA/Full/ReLoRA/Control runner paths share setup.
The UI toggles update the explicit selection as well as the weight.

The penalties use FP32 `x0 = noisy - sigma*velocity`, with the outer2x2 packing
undone before per-channel spatial statistics. This remains the normalized
training domain, not the raw VAE decoder domain. Adaptive weight is1-sigma;
model time1000*sigma is not passed to these penalties. The terms are added after
flow/guidance/reconstruction mixing and before optional crop decode. No VAE
decode is needed; existing per-sample flow metrics retain their previous meaning
and the weighted penalties have separate metrics. Shared Energy norm calculation
now uses a finite zero-norm subgradient. Image quality/convergence is unaccepted.
See `docs/audits/MOSS_IMAGE_REGULARIZATION_2026_10.md`.


MOSS consumes `debug_latents`, `debug_latents_every`, `qwen_debug_latent_view`,
`convergence_diagnostics_enable` and `convergence_diagnostics_interval`.
Debug dumps preserve outer2x2-packed normalized BCHW tensors, native time1000*sigma,
noise-minus-clean velocity, recovered x0, actual CFG-null role and caption context.
Pixel mode decodes target/noisy/x0 (and selected null teacher if present) after
backward with frozen FP32 codec execution and restored residency/RNG/modes.

Diagnostics snapshot one detached first item from the last completed training
microbatch: its clean/noisy latents, actual text/mask and paired Control image.
At the first completed MNT batch boundary crossing an interval, independently of
scheduled previews, an isolated conditional-Euler solve starts at that exact
exposure. `sample_steps` controls its depth and must be positive; interval0
suppresses evaluation. The three companion images and six shared metrics use
this training target, never an unrelated preview reference. Single x0 is the
training-forward prediction before its update; the rollout uses diagnostic-time
weights. JSON receipts retain actual/due steps, sigma, target and timing roles.
Thus trajectory gap also spans any intervening optimizer update. This is a
monitoring signal, not convergence or quality acceptance. Diagnostic progress
uses the shared sampling channel and returns to training; cancellation is polled
per Euler stage. See `docs/audits/MOSS_IMAGE_DIAGNOSTICS_2026_10.md`.


### MOSS native complete-coverage partitions

The existing `dit_partition_*` fields apply to native MOSS image training (LoRA/Full/ReLoRA and paired/outpaint Control), including caption/Qwen scopes. The grid is packed H×W; MOSS accepts odd halo and normalizes legacy `qwen_partition_*` aliases before preflight. Non-reentrant replay preserves ordinary autograd and whole-image auxiliary losses over stitched cores. Native-grid residual/gated/hybrid U-Nets support aligned complete-coverage partitions and global summaries; equipped spatial parent grids and calibrated target-native codecs are supported, U-Net folded BlockSkip and conventional streaming follow their dedicated contracts below. Native flat depth transforms are supported with immutable per-tile plans. Full local refiners stitch the external base prediction and restored feature cores before one full-canvas refiner call. Native Full/LoRA/FP32 ReLoRA/Control support global summaries. Fixed four-region plans require at least two packed tokens on each axis. Full-frame previews stay native. See the [CPU acceptance boundary](../../../docs/audits/MOSS_IMAGE_PARTITION_TRAINING_2026_10.md).


MOSS supports `qwen_cfg_null_sigma_schedule=true` for active stochastic guidance and a positive aligned CFG-null rate. A shared per-image/sigma draw chooses guided loss with `p(sigma)`; ordinary native-null MSE receives probability `(1-p)*cfg_uncond_drop_rate`. MNT>1 requires `cfg_uncond_drop_per_mnt=true`. Frozen and trainable Qwen conditioning follows the selected label at MNT=1 and MNT>1; runtime/companion recipes bind the settings. See `docs/audits/MOSS_IMAGE_SIGMA_NULL_2026_10.md`.


MOSS consumes `qwen_full_kv_query_chunk_tokens` in caption-bridge/joint attention; zero retains dense dispatch. Queries split after RoPE and retain complete current-stream K/V. With partitions this is tile-local context. Positive counts bind runtime/ReLoRA continuation recipes; GPU memory/performance remains unaccepted. See `docs/audits/MOSS_IMAGE_QUERY_CHUNKS_2026_10.md`.


MOSS native `full_finetune` accepts `dit_partition_global_adapter_enabled`, `dit_partition_global_rank`, and `dit_partition_global_tokens` with their legacy aliases. Partition training and `train_unet=true` are required. FP32 global-summary masters are saved/restored in single/sharded Full artifacts and ConvRot inference export, including full-frame generation. Saved summary dimensions cannot be changed or disabled during training. Control summary payload ownership/restoration is described below. See `docs/audits/MOSS_IMAGE_PARTITION_GLOBAL_FULL_2026_10.md`.


MOSS native LoRA (including accepted LoHa/LoKr and floating DoRA variants) can also train global summaries. The complete FP32 payload records the original summary identity; generation adds `strength*(trained_summary-original_summary)` to the unmodified original branch, respecting UNet selection and step windows. `unet_layer_weights.moss_partition_global_adapter` adjusts its output delta independently of native linear targets. Missing/invalid/source-mismatched payloads refuse before installation or training resume. Unload/cancellation/model replacement removes owned contributions. See `docs/audits/MOSS_IMAGE_PARTITION_GLOBAL_LORA_2026_10.md`.

Native FP32 ReLoRA accepts the same global-summary controls. Summary weights and optimizer state remain outside Linear factor merge/reset; cumulative generation artifacts carry the same source-bound payload while exact `.moss-resume` companions bind dimensions/source and preserve only merged Linear bases/live factors. Existing FP32/materialization, accumulation and companion requirements remain. See `docs/audits/MOSS_IMAGE_PARTITION_GLOBAL_RELORA_2026_10.md`.

Native Control also owns global summaries with partition training enabled; train_unet remains false and the base DiT stays frozen. The summary shares one FP32 parameter owner with the execution tree and exports inside the same Control artifact via `moss_control_global` plus `sushi.moss.partition_global`. Generation loads source-bound output differences into request-owned Control modules, follows Control strength/half-open window/spatial gate, and accepts `layer_weights.GLOBAL`. `GET /controlnets/{controlnet_path}/info` reports GLOBAL when present. Control/Qwen warmstarts and strict resume preserve the complete artifact; new summaries may warmstart older Control weights. See `docs/audits/MOSS_IMAGE_PARTITION_GLOBAL_CONTROL_2026_10.md`.

MOSS native-codec residual/gated/hybrid U-Net partitions support all four training methods and source-bound global summaries. Core origins/extents and halo windows align to cumulative region downsampling; halo rounds outward. Coarse RoPE uses full coarse-canvas coordinates. REPA assembles the tapped physical grid, including coarse taps. `moss-partition-unet-v1` binds topology/alignment in runtime and exact ReLoRA companion recipes; native unequipped recipes remain v1. Fixed splits need at least two aligned cells along the selected axis (both axes for four-way); threshold mode falls back to a full-frame step when the aligned grid is too small. Equipped spatial parent grids and calibrated target-native codecs are supported. Codec inputs and estimated noise use the full external canvas; summaries use aligned full-canvas K/V. Adapter/Control payloads bind the original serialized alignment before runtime dtype conversion. Control crops use the actual external pixel stride. Full local refiners run after full-canvas base/feature core assembly; U-Net folded BlockSkip uses dense teacher values and identity joint-block surrogate gradients with live dense structural operators; conventional streaming follows the contract below; native flat depth transforms are supported. See `docs/audits/MOSS_IMAGE_UNET_PARTITION_2026_10.md`, `docs/audits/MOSS_IMAGE_PARENT_PARTITION_2026_10.md` and `docs/audits/MOSS_IMAGE_CODEC_PARTITION_2026_10.md`.

Hybrid partition halo uses the shared convolution/interpolation context radius before outward alignment. Runtime/companion recipes bind the resolved halo policy, and receipts expose requested/resolved values. Default U-Net presets can resolve from the selected model header without an explicit spec.

MOSS Full structure transitions support native and calibrated-codec checkpoints.
The raw codec channels/compression and calibrated coefficients remain fixed;
source runtime and REPA recipes are checked apart from the explicit topology
change. Pending gradients, partial accumulation and unverifiable optimizer
algorithms are refused. See the
[MOSS transition audit](../../../docs/audits/MOSS_IMAGE_STRUCTURE_TRANSITION_2026_10.md).

MOSS Full partition/refiner execution retains all three update modes, optional global summaries, live Qwen, EMA and pixel REPA in joint/base_only mode. Its runtime recipe binds the full-canvas application and feature tap; full feature/refiner canvases remain resident. See [the CPU audit](../../../docs/audits/MOSS_IMAGE_PARTITION_REFINER_2026_10.md).

MOSS native flat partitions support TREAD, stochastic depth and folded BlockSkip with LoRA/Full/FP32 ReLoRA and optional global summaries. Each tile samples its batch-shared plan before checkpoint execution and restores that plan for backward replay, preserving body dropout RNG. Calibrated flat codecs, live Qwen and compatible REPA taps are CPU verified; Full local refiners support all three update modes on flat grids, including frozen/evaluated DiT execution in refiner_only; generation/previews do not apply training depth plans. U-Net folded BlockSkip is supported as described below; Control depth and conventional streaming are supported under the versioned policy described below. See [the CPU audit](../../../docs/audits/MOSS_IMAGE_PARTITION_DEPTH_2026_10.md).

MOSS Full local refiners support native flat TREAD, stochastic depth and folded
BlockSkip in all three update modes, on full-frame or partitioned execution.
`refiner_only` evaluates/freezes the base DiT while retaining the training depth
plan and live Qwen conditioning gradients. Refined prediction and features use
the complete restored grid; partition replay retains immutable per-tile plans.
Generation and previews run without training depth plans. See
[the CPU audit](../../../docs/audits/MOSS_IMAGE_REFINER_DEPTH_2026_10.md).

MOSS U-Net stochastic depth (`block_skip_rate`, protected native block span)
supports resident Full/LoRA/FP32 ReLoRA across residual/gated/parent/hybrid
grids. The same batch-shared native-block mask applies across resolutions and
teacher/encoder replay. Partition plans still choose one mask per tile before
checkpoint execution. Encoder replay captures the original per-block checkpoint
policy so refiner-only conditioning gradients remain valid after their forward
context exits. Full refiners, calibrated/fresh paired codecs, Qwen/EMA and
compatible REPA taps retain their ordinary ownership. Control depth and conventional streaming are supported under the versioned policy described below. Runtime recipes
bind `moss-unet-stochastic-v1` with the complete topology and replay policy.
See [the CPU audit](../../../docs/audits/MOSS_IMAGE_UNET_STOCHASTIC_2026_10.md).

MOSS U-Net TREAD uses the existing `tread_*` controls. Each routed joint block
gathers selected image rows and every true-length caption copy, gathers the
current physical rotary rows, then scatters its result back before dense
structural operators. Batch-shared plans for every declared grid are drawn in
first topology order before body checkpoints; a tile's complete plan is prepared
before tile checkpoint execution and remains fixed through teacher/encoder
replay. Native flat gather-once spans remain unchanged. The runtime recipe binds
`moss-unet-routing-v1`, topology, sampling order and dense transport policy.
`routing_grids` receipts expose per-tile physical shapes and kept/input counts;
a single external-grid kept count does not describe U-Net routing. Full refiners,
Qwen/EMA, paired codecs and compatible REPA taps are CPU verified. Control and conventional streaming follow the policy below. See
[the CPU audit](../../../docs/audits/MOSS_IMAGE_UNET_ROUTING_2026_10.md).


MOSS U-Net folded BlockSkip uses the existing `blockskip_enable/front/back` controls
with resident Full/LoRA/FP32 ReLoRA. Dense no-grad teacher values are corrected by
zero-valued surrogate differences. Skipped joint-block Jacobians are identity;
owned dense pooling/upsampling/gates/parent/hybrid operators retain autograd.
Corrected final features and predictions feed one Full refiner call after tile
cores are stitched. REPA taps must lie in the unskipped middle. No-grad execution
and zero spans use one dense pass. Native flat Fold is unchanged. The strict
`moss-unet-folded-v1` runtime recipe binds topology and approximation policy.
Control and conventional streaming follow the policy below; folded BlockSkip still refuses TREAD and stochastic-depth combinations.
Dropout draws differ from flat span Fold; GPU savings/quality are unaccepted.
See [the CPU audit](../../../docs/audits/MOSS_IMAGE_UNET_FOLDED_2026_10.md).


MOSS LoRA/Control can combine `blocks_to_swap>0` with
`block_swap_h2d_only=true`. Only immutable joint tensors are streamed; all
trainable leaves stay resident, so ordinary optimizer stepping supports
accumulation, MNT and EMA. Complete-coverage partitions/global summaries are
supported, including gated teacher and compressed-skip encoder replay. Gradient
checkpointing is required and swapped tail blocks always checkpoint, even with
a zero resident prefix. New block checkpoint contexts distinguish tile replay
from actual block backward recomputation. The `moss-frozen-training-swap-v1`
runtime recipe binds frozen ownership and conventional backward. Full/ReLoRA
must retain mutable writeback with H2D-only false; mutable partition streaming
is still refused. Refiner and training-depth combinations remain refused.
CPU transfer emulation is not real CUDA transfer acceptance. See
[the CPU audit](../../../docs/audits/MOSS_IMAGE_FROZEN_SWAP_2026_10.md).


MOSS Full/ReLoRA partitions now support conventional block streaming with
H2D-only false. Full retains stable CPU weight/gradient masters and requires
CPU-compatible AdamW/Adafactor; ReLoRA retains resident factors and refreshes CPU
merge targets before root calls. Complete accumulation precedes optimizer steps;
Full EMA, Qwen, GAS/MNT, artifacts and strict continuation have CPU acceptance.
Host RAM/gradient-transfer costs increase. Actual CUDA, refiner/depth compositions
and further ownership/optimizer combinations remain pending. See
[the CPU audit](../../../docs/audits/MOSS_IMAGE_PARTITION_STREAMING_2026_10.md).


### MOSS partition depth/refiner streaming follow-up

Conventional partition streaming also supports TREAD, stochastic depth and folded BlockSkip for Full/ReLoRA and frozen H2D-only LoRA; Full host-gradient streaming supports all three local-refiner update modes after full-canvas assembly. H2D-only Control depth is now supported (see the Control depth audit); mutable fused streaming remains refused; real CUDA acceptance is pending. See `docs/audits/MOSS_IMAGE_DEPTH_STREAMING_2026_10.md` for CPU acceptance and the implementation table.


### MOSS full-frame conventional streaming

Full/ReLoRA select conventional streaming for AdamW, accumulation, EMA, depth transforms or a local refiner, as well as partition requests. Full host-gradient masters require AdamW/Adafactor; unchanged plain fused requests retain their path. Full-frame TREAD/stochastic/folded depth, H2D-only LoRA and all Full refiner modes are supported. Optional global summaries can train on the full canvas in Full/LoRA/ReLoRA/Control with strict saved dimensions/source/codec identity. Full-frame and partition continuation have distinct recipes. CPU acceptance and limits: `docs/audits/MOSS_IMAGE_FULL_FRAME_STREAMING_2026_10.md`.


### MOSS explicit ConvRot training modes

The three existing `qwen_convrot_*` fields also configure MOSS LoRA. `auto` preserves the existing native execution; `dequant` records a decoded-base forward, while `transient_bf16`, `cached_bf16` and `prefetch_bf16` select the shared frozen ConvRot autograd paths. Optimized overrides require a packed DiT, CUDA, BF16 weights and BF16 training; cached modes refuse Block Swap. Mutable Full and ReLoRA overrides are refused; frozen refiner-only Full and Control follow the acceptance sections below. Saved adapters bind the exact base function and packed target set for continuation and generation. Backward caches are nonpersistent, released on model moves and training exit, and prefetch rebuilds lazily. CPU acceptance uses substituted kernels; actual CUDA speed, memory and quality remain pending. See `docs/audits/MOSS_IMAGE_CONVROT_TRAINING_2026_10.md` for the implementation table and limits.


### MOSS block compilation

Existing `torch_compile`/`torch_compile_dynamic` configure resident Full, LoRA/LoHa/LoKr/floating DoRA, FP32 ReLoRA and native Control training. Native caption and joint block forwards compile in place; root U-Net/partition/REPA/checkpoint orchestration, Qwen and Control branches stay eager. ReLoRA merge/reset executes outside compiled blocks. Modes and dynamic-shape policy bind exact continuation. Setup/forward failures fall back per block while checkpoint early-stop propagates; backward errors stop training. Block Swap remains refused. CPU numerical/lifecycle acceptance and physical Inductor evidence are distinct from pending CUDA speed/VRAM/quality and optimized-ConvRot cross-products. See `docs/audits/MOSS_IMAGE_COMPILE_ADAPTERS_2026_10.md` and the earlier Full/refiner audits.


### MOSS optimizer groups

`num_optimizer_groups` now selects component-preserving fused optimizers with mutable Block Swap. Bins follow physical joint-block boundaries, with caption/Qwen/resident parameters outside the streamed bins. The requested count is an upper bound; the live layout checks the maximum simultaneously held blocks against ring capacity. Native AdamW/Adafactor, GAS1 and no EMA are required. Every MNT backward updates weights; global-norm clipping is unavailable. Per-component rates, hyperparameters, schedules and layer decay survive splitting. All optimizer states and group layout participate in continuation; ReLoRA full-reset empty states require an explicit merge/step/class/name marker. Normal completion and early failures remove hooks. Frozen swap, partitions, depth transforms and compile remain refused. CPU transfer-stub acceptance is separate from GPU memory/speed/quality. See `docs/audits/MOSS_IMAGE_OPTIMIZER_GROUPS_2026_10.md`.


### MOSS compiled backbone with eager local refiner

Resident Full block compilation now composes with all local-refiner update modes. Caption/joint blocks compile in place; the refiner, root U-Net, full-canvas partition/feature assembly and Qwen remain eager. FP32/BF16 input/all-parameter gradients and physical CPU Inductor are verified. Joint/refiner-only/base-only training retains Qwen conditioning gradients, EMA, pending-gradient continuation, calibrated codecs, global summaries and artifact generation; joint/base-only pixel REPA remains valid. Existing Full/materialization/bundle/ownership rules apply, and compilation still refuses Block Swap. See `docs/audits/MOSS_IMAGE_COMPILE_REFINER_2026_10.md` for tested scope and remaining CUDA/quality/owner UI gates.


## MOSS checkpoint-input CPU storage

The existing CPU checkpoint controls reach selected joint-block and differentiable tile inputs for LoRA/Full/FP32 ReLoRA/native Control. Sync v1 keeps standard non-reentrant CPU storage. Async v2 stages D2H/H2D with the shared event-ordered bounded engine, sharing the existing pinned budget with async activation dispatch or owning the pool per complete forward/backward attempt. Cleanup precedes OOM retries; private checkpoint byte counters preserve dispatcher accounting, and old arena generations reject delayed backward. Active mode/budget bind exact continuation; older pinned-restore v1 states require a fresh run. CPU-only runs bypass CUDA allocation/query, and disabled defaults retain older recipes. Caption/Qwen/refiner activation policies stay unchanged. CPU protocol/gradient/training/continuation/compiler evidence and remaining real-CUDA/owner UI gates are recorded in `docs/audits/MOSS_IMAGE_ASYNC_CHECKPOINT_2026_10.md`; the original sync/pinned-restore milestone remains in `docs/audits/MOSS_IMAGE_CHECKPOINT_OFFLOAD_2026_10.md`.


### MOSS activation dispatch

Existing activation-dispatch controls now have CPU policy/integration acceptance across Full/LoRA/FP32 ReLoRA/native Control. Independent gradients, packed parent-hybrid/global-summary/live-Qwen pending continuation, fast/offload/proactive-split/fixed-batch decisions and retry-pool generations are exercised with synthetic CUDA telemetry and host-backed copies. CPU execution bypasses CUDA availability/allocator queries; UI defaults come from the schema. Physical GPU peaks, DMA, VRAM/speed/quality and remaining combinations stay pending. See `docs/audits/MOSS_IMAGE_ACTIVATION_DISPATCH_2026_10.md`.


### MOSS Control depth and learning rates

Native Control residual blocks now share the physical depth of their matching joint blocks for layer-wise LR decay; the conditioning encoder remains unscaled. Active Control depth semantics/factor bind exact continuation, with legacy unmapped states requiring a fresh run. Independent all-parameter AdamW deltas, nine actual Full/LoRA/Control schedules, ReLoRA restarts, base/zero component rates, packed U-Net/Qwen pending continuation and grouped Control are CPU verified. CUDA/quality and remaining combinations remain pending. See `docs/audits/MOSS_IMAGE_LEARNING_RATES_2026_10.md`.


### MOSS learning-rate form follow-up

The shared form now reads all LR defaults from the schema, preserves drafts/overrides, rejects incomplete base/component rates at submit/preset save, exposes MOSS caption/Control component schedules and renders labeled server-sampled component curves. Detailed controls follow component overrides, with edit-loading and stale-response guards. Node/CPU HTTP acceptance is separate from owner build/browser and GPU gates; see `docs/audits/MOSS_IMAGE_LR_UI_2026_10.md`.

### MOSS epoch crop augmentation

`crop_augment_enable=true` with `enable_bucketing=true` now applies actual epoch-dynamic image crops for LoRA/Full/FP32 ReLoRA. Existing crop fields use schema defaults. MOSS forces on-the-fly latent encoding and uses codec/U-Net pixel alignment; active policy, effective resolution grid/mode and alignment bind exact continuation. It consumes no SDXL time_ids. Online injection has bounded support through durable epoch journals; see `docs/audits/MOSS_IMAGE_ONLINE_CROP_2026_10.md`. See `docs/audits/MOSS_IMAGE_CROP_AUGMENTATION_2026_10.md` for CPU acceptance and remaining combinations.

MOSS Control also supports epoch crops with resize bucketing: paired maps are cropped in normalized original-canvas coordinates, CPU detectors receive cropped/resized source pixels, and outpaint known regions follow the target crop. Pre-generated condition caches include the crop coordinates. The active Control runtime recipe binds the geometry policy; non-MOSS outpaint restrictions remain unchanged. See `docs/audits/MOSS_IMAGE_CONTROL_CROP_2026_10.md`.

MOSS epoch crops now compose with `priority_training` entry order and repetition. Both priority and ordinary batches retain the same epoch crop plan; exact per-epoch counts include entry/bucket boundaries and multiplier. Effective entries/multiplier/timing bind continuation and are fixed within a run. MOSS Control preserves priority in generated YAML; its noncrop ordinary batches retain paired conditions and bind a new reference policy. Online crop journals are supported separately; the priority/online cross-product remains unaccepted. See `docs/audits/MOSS_IMAGE_PRIORITY_CROP_2026_10.md`.

MOSS epoch crops now support `res_curriculum_enable`, `res_curriculum_warmup_steps` and `res_curriculum_warmup_scale` together. Normal/warmup planners use actual codec/U-Net alignment; the switch follows cumulative whole warmup epochs using actual batch counts × MNT, including priority repetition. Active effective grids/options/switch epoch bind continuation. UI values follow the schema. Concept ordering and online injection have bounded combined support described below; dataset rebase and schedule extension remain unaccepted. See `docs/audits/MOSS_IMAGE_CURRICULUM_CROP_2026_10.md`.

MOSS ReLoRA full-reset checkpoints with intentionally empty optimizer moments now carry `moss_relora_named_reset`. Exact restore validates class, named group ownership, merge/checkpoint boundary and the empty-name set, preserving group LR rather than scheduling a fresh-parameter warmup. Complete-empty runtime payloads retain their named proof via the MOSS handler; other architectures retain the existing path. Legacy merged/empty states without proof refuse; complete-moment legacy states are unaffected. See the curriculum/reset audit above.


MOSS selected inherited calibrated-codec epoch crops now have CPU acceptance with resolution curriculum and pixel REPA across Full/LoRA/FP32 ReLoRA/native Control. Selected MSE auxiliary-loss, priority and outpaint cases retain frozen codec state, train the projector and reproduce model/optimizer/pending gradients after continuation. Trained artifacts generate with matching codec geometry and identity metadata. Public create/edit/params/YAML/preflight accepts the combined existing options. This matrix uses tiny floating FP32 fixtures and a synthetic frozen teacher; official-weight GPU/quality, real teacher domains and remaining combinations stay pending. See `docs/audits/MOSS_IMAGE_CODEC_CROP_OBJECTIVES_2026_10.md`.


MOSS `concept_batch_order` now composes with resolution curriculum when epoch crop augmentation and bucketing are enabled; CPU acceptance uses resize bucketing. Warmup counts actual focus/background/replay and fixed/uniform multiplied batches per physical crop grid, times MNT. The loaded checkpoint's concept seed is read before grid planning; the active concept hash/seed and effective schedule bind continuation. Per-epoch saved batch counts follow the actual concept plan. Priority remains refused. Online injection composes with concept ordering when epoch crops/bucketing are enabled; see `docs/audits/MOSS_IMAGE_ONLINE_CONCEPT_2026_10.md`. Noncrop concept curriculum now has separate support described in `docs/audits/MOSS_IMAGE_CONCEPT_RESOLUTION_2026_10.md`. See `docs/audits/MOSS_IMAGE_CONCEPT_CURRICULUM_2026_10.md` for CPU evidence and limits.


MOSS concept resolution curriculum also works without epoch crops: resize bucketing uses deterministic per-item/epoch max/random geometry, or disabled bucketing uses the shared original-size area fit. Actual focus/background/replay/multiplier counts determine the complete warmup epoch and total epoch-based steps. Phase geometry is applied before latent caching; disk caches generate missing shapes per epoch, while swap/immediate encoding keep their existing modes. Disk latents retain the shared center-crop pixel policy, including regeneration; the exercised immediate/swap path uses resize. Active grid, geometry, pixel policy, seed, concept and count digest bind exact continuation. `resolution_precompute` reports planning progress without advancing training steps. See `docs/audits/MOSS_IMAGE_CONCEPT_RESOLUTION_2026_10.md` for bounded CPU evidence and remaining cross-products.

MOSS online image injection with epoch crops accepts the existing enable/interval/ratio controls. Ready images are snapshotted at epoch planning, then grouped by actual physical crop geometry. Save `.moss-online` alongside training checkpoints: compressed source bytes and immutable schedules bind exact replay of recorded epochs through matching optimizer/training-state proof. Unrecorded future epochs collect fresh external inputs. Native Control needs generated CPU conditions or outpaint; online concept ordering journals its combined source pool and final occurrence/caption schedule, using epoch crops or ordinary max/random/no-bucket geometry. Resolution curriculum now uses recorded complete-epoch counts and compact cumulative proof; see `docs/audits/MOSS_IMAGE_ONLINE_CURRICULUM_2026_10.md`. Nonconcept noncrop online injection retains its earlier behavior. See `docs/audits/MOSS_IMAGE_ONLINE_CROP_2026_10.md` for CPU acceptance and boundaries.

With MOSS online epoch crops and resolution curriculum, warmup uses the actual recorded ordinary plus injected batches times MNT. The switch is the next complete-epoch boundary after the requested count. Each journal persists phase, prior actual batches and compact base-count history, bound to matching optimizer/training state. Future totals estimate ordinary-only batches until collection; observed phase/count changes reanchor the existing LR timeline. Explicit total_steps retains its bound and derives effective epochs by the shared trainer rule. Keep `.moss-online` with training checkpoints. Online plus concept ordering now uses the combined ordinary/captured pool; regrouping may reduce partial batches, so the effective batch delta can be negative. Canonical source identities preserve classification/caption/exposure replay after moving the run folder. See `docs/audits/MOSS_IMAGE_ONLINE_CONCEPT_2026_10.md`. See `docs/audits/MOSS_IMAGE_ONLINE_CURRICULUM_2026_10.md`.

MOSS online collectors automatically isolate weighted path/query draws in a private run-seeded stream. No new REST option is needed. Runtime recipe and crop-journal policy bind the RNG format; old online checkpoints without this contract require a fresh run for exact continuation. Drawn seeds are verified/restored before strict batch-signature comparison and collector creation; explicit configured-seed changes still refuse. Unrecorded future queries/images remain fresh and ordinary noncrop online batch schedules remain volatile. See `docs/audits/MOSS_IMAGE_ONLINE_RNG_2026_10.md` for transport-mocked actual-worker CPU acceptance.

MOSS online concept plans also support ordinary max/random bucketing or aligned no-bucket area fitting with crop augmentation disabled. Owned sources retain original dimensions and selected physical geometry, and canonical IDs bind random bucket draws, caption/exposure order and saved latent window keys across moved run folders. Warmup follows actual combined epoch batches times MNT, including signed regrouping deltas. On-the-fly or windowed latent encoding is required; disk latent caching is refused for external online inputs. Existing text mode restrictions still apply to multiplied exposures. See `docs/audits/MOSS_IMAGE_ONLINE_RESOLUTION_2026_10.md`.

For MOSS ordinary-geometry online Control, resize, center-crop and random-crop fitting align the target, paired/generated conditions and outpaint known pixels. Random crop retains encode-time draws and buffered reuse; exact resized-canvas coordinates accompany saved latent windows. Dynamic `pre_generate` conditions cache on demand once the crop is known. This is separate from random bucket selection (`multi_resolution_mode=random`). See `docs/audits/MOSS_IMAGE_DYNAMIC_CROP_2026_10.md` for CPU acceptance boundaries.

MOSS native Control also supports ordinary center/random pixel crops without online collection or concept ordering, including priority training. Center fitting derives from original source dimensions. Random fitting keeps its encode-time draws and stores exact geometry with latent windows through the standalone MOSS runtime state. Pixel strategy binds continuation; disk latent caches remain refused. See `docs/audits/MOSS_IMAGE_ORDINARY_CONTROL_FIT_2026_10.md`.

MOSS native Control supports offline disk latents for resize/center-crop fitting, including priority ordering. A versioned transform/device-specific namespace separates the new producer from legacy center-only caches. Source/transform-seeded posterior draws preserve global RNG and reproduce missing latents during setup or training. Random/epoch crops and online collection still require on-the-fly encoding. See `docs/audits/MOSS_IMAGE_CONTROL_DISK_LATENTS_2026_10.md` for CPU acceptance boundaries.

MOSS native Control REPA follows exact target bucket pixels for recorded random-crop latent windows and offline resize/center disk latents. Saved resized-canvas geometry reconstructs the teacher view, including upscaled source crops. The versioned Control transport binds continuation; older affected Control REPA optimizer/runtime states require fresh compatible training. Other architectures keep their shared refusal. See `docs/audits/MOSS_IMAGE_CONTROL_REPA_PIXELS_2026_10.md` for CPU acceptance and remaining scope.

MOSS journaled online Control REPA can reopen owned source images for immediate or windowed latents, including resize/center/random pixel fitting, combined concept exposures and resolution warmup. Its startup notice distinguishes owned journals from ephemeral injected images. Ephemeral swap prefill reads ready-image bytes; released pixels retain the injected-only REPA skip policy, while Outpaint-retained pixels remain usable by the teacher; warning emission no longer depends on a later conditional import. See `docs/audits/MOSS_IMAGE_ONLINE_CONTROL_REPA_2026_10.md` for CPU scope and remaining acceptance.


### MOSS Control training depth

Native Control accepts the existing TREAD, stochastic-depth and folded BlockSkip
options on flat or inherited U-Net topologies. TREAD applies Control on the full
physical spatial grid before each routed joint block, gathers only DiT image
rows plus all text rows, and scatters before the next Control injection. Control
computation stays dense. Stochastic depth skips Control and DiT together and
rescales their combined residual by `1/(1-rate)`. An all-dropped Control batch
retains backward through a transient input leaf without fabricating owned
parameter gradients or optimizer state. Folded BlockSkip freezes and
excludes outer Control block parameters from the optimizer, while middle blocks
and the shared conditioning encoder retain gradients. All blocks remain in
artifacts and run during dense previews/generation. U-Net folded execution uses
dense teacher values with identity outer joint-block surrogate Jacobians.

`moss_control_training_depth` records the versioned training policy in Control
artifacts. Resume requires identical policy before loading trained tensors;
legacy artifacts without depth metadata retain ordinary no-depth continuation.
A fresh pretrained-Control warmstart may choose a new depth policy. The runtime
recipe additionally binds this policy for pending-gradient/optimizer restoration.
H2D-only Control streaming uses conventional backward with resident trainable
leaves; mutable fused/grouped streaming is refused with depth transforms.
Full/ReLoRA conventional streaming and H2D-only LoRA streaming keep their
existing boundaries. GPU transfers/performance and official-weight quality
remain pending. See `docs/audits/MOSS_IMAGE_CONTROL_DEPTH_2026_10.md`.


MOSS plain-codec migration accepts saved residual/gated/hybrid U-Nets and
compatible Full local refiners on native target grids. Structure/refiner weights
are preserved; model identity, refiner codec/feature signatures and export
metadata are rebased. Original refiner resize history is archived in the
versioned migration receipt, with its original hashes. Calibration fits the base
prediction before the retained refiner while measuring final held-out output.
Failure/cancel restores declarations and Parameter identities. The existing
public CPU job accepts these structures; preserve-N/D hidden grids are covered below, while reversible source-grid conversion and
exact cross-codec run continuation remain pending. A new run is required; optional shared-moment initialization is described below. See
`docs/audits/MOSS_IMAGE_NATIVE_IO_STRUCTURE_2026_10.md`.


MOSS conversion request `optimizer_state=shared` additionally emits a separate
`moss_optimizer_seed.pt`; `fresh` remains the SSOT default. A new resident Full
run explicitly selects it with `moss_optimizer_warmstart_path` and AdamW or
Adafactor. The seed and initial weights, codec/topology/refiner, algorithm,
moment options and shapes must match. Shared active/parked moments and ages
transfer; changed IO/global projections reset. Dataset position, RNG, scheduler,
EMA and pending gradients start fresh. Normal checkpoint resume does not reread
the seed, and initialization provenance is retained in saved weights/runtime and
generation metadata. Other methods, Block Swap, Schedule-Free and unknown
optimizer algorithms refuse this warmstart. See
`docs/audits/MOSS_IMAGE_OPTIMIZER_WARMSTART_2026_10.md`.


MOSS native-grid Parent legacy-to-plain conversion is now available offline and
through the existing CPU job, with saved residual/hybrid structure and compatible
local refiners. Learned fine input and clean phase bias are folded; those moments
reset in shared AdamW/Adafactor seeds. Parent output calibration fits native phase
selection/averaging with a 4*hidden-width FP64 design. It remains approximate and
uses more host memory. Preserve-N/D hidden grids are covered below. Reversible source-grid transport
and complete cross-codec continuation remain pending. See `docs/audits/MOSS_IMAGE_NATIVE_IO_PARENT_2026_10.md`.


MOSS preserve-N/D `hidden_grid` legacy sources now convert offline and through
the public CPU job when the alignment, Parent lattice and physical codec strides
agree. The conversion receipt retains source/target scale and token-stride
geometry and reload binds the target scale. Actual codec factors2/16, bundled/
locator restore without the old VAE, calibrated Hybrid/refiner conversion,
selected Full/LoRA/ReLoRA/Control/LyCORIS continuation and generation are CPU
verified. Target-channel sources are covered in the next follow-up. Reversible source-grid
transport and exact cross-codec source-run continuation remain pending. See
`docs/audits/MOSS_IMAGE_NATIVE_IO_HIDDEN_GRID_2026_10.md`.


MOSS auto/target `target_channels_v1` checkpoints now support the existing plain
codec conversion job. Learned central input-halo and clean-bias coefficients
fold into patch projections; Parent fine/phase values stay in target coordinates.
Corrected global summaries become plain FP32 biased K/V/Q projections, with
backward-compatible metadata and complete teacher calibration/rollback. IO-owner
moments reset in optional seeds; unchanged trunk/refiner/summary-output states
may initialize a new run. Actual codec restore, selected Full/LoRA/ReLoRA/Control/
LyCORIS continuation, retired-R/refiner history and INT8 ConvRot artifact/CPU
runtime are verified. Quality and other products remain bounded. See
`docs/audits/MOSS_IMAGE_NATIVE_IO_TARGET_CHANNEL_2026_10.md`.


MOSS clean-head conversion uses the existing
`POST /api/v1/training/runs/{id}/native-io` job with
`{"output_prediction":"sample","calibration_manifest":"<local plan.json>","ridge":0.01,"optimizer_state":"fresh"}`.
The default output remains plain velocity IO. Clean sources must be calibrated
target-channel velocity checkpoints without a velocity refiner; the result
retains input/global corrections and Parent/U-Net topology. CLI equivalent:
`tools/convert_moss_image_native_io.py <source> <new_dir> --output-prediction sample --calibration-manifest <plan.json> --ridge 0.01`.
Use repo venv Python. Source checkpoints are not overwritten.

For the result, training `prediction_target=auto|sample` requests direct clean
predictions. Native velocity artifacts keep `auto|velocity`. Generation and
training previews always feed physical velocity to native flow samplers. Clean
training does not divide by sigma; sigma0 is valid. Fresh local refiners declare
an x0 port. The new time projection shares `vae_swap_io_lr_factor` with the
native readout. Fitting is approximate and does not establish image quality;
see `docs/audits/MOSS_IMAGE_CLEAN_IO_2026_10.md`.


MOSS inherited frozen-refiner LoRA/Control also accept explicit `transient_bf16`,
`cached_bf16` and `prefetch_bf16` ConvRot execution with CUDA and BF16
weights/training. Cached modes refuse Block Swap; transient may use the existing
H2D-only path. The refiner remains frozen and resident. Source/refiner identity
and the selected base function bind save/resume/generation; live execution drift
refuses before joint layers. Mutable Full/ReLoRA optimized overrides, FP8 with an
explicit ConvRot override, and refiner creation/updates through LoRA/Control remain
refused. CPU substitutes exercise the real frozen autograd nodes and artifact
wiring; physical CUDA performance/quality remains unverified. See
`docs/audits/MOSS_IMAGE_OPTIMIZED_FROZEN_REFINER_2026_10.md`.


MOSS Control records explicit ConvRot base execution in its self-contained
artifact. Normal resume and weights-only initialization require the same base
function. Generation registers Control windows on the shared adapter executor;
zero per-entry strength, inactive windows and cleanup restore the source
function. Mixed LoRA/Control requests must agree on one base function before
installation. Control text adapters retain their existing global application;
a text adapter with a declared base-function request may keep that request
active outside the spatial Control window. See
`docs/audits/MOSS_IMAGE_CONVROT_CONTROL_2026_10.md`.


MOSS Full `latent_refiner_training_mode: refiner_only` may select explicit
`dequant`, `transient_bf16`, `cached_bf16` or `prefetch_bf16`. The DiT remains
frozen, the refiner retains FP32 masters, and optional Qwen training retains its
independent ownership. Optimized modes require CUDA/BF16; cached modes exclude
Block Swap. Saved optimized Full files contain `moss_dit_execution` with
`convrot-bf16-kernel-v1` and a matching `moss_convrot_base_forward` record.
Loading requires BF16 compute. Auto follows that function in compatible
Full/LoRA/Control runs; ReLoRA and mutable Full scopes need separate conversion.
The decoded format remains readable under its previous dtype contract. See
`docs/audits/MOSS_IMAGE_FULL_CONVROT_2026_10.md` for verification boundaries.


### MOSS packed-weight materialization

`POST /api/v1/training/runs/{id}/materialize` accepts canonical `checkpoint`
(null means latest complete step file) and `cpu_threads` defaults from
`/api/v1/schema/moss-materialization-defaults`. GET inspects persistent worker
status; POST `/materialize/cancel` requires the observed `job_id`.
Only stopped/completed MOSS Full runs with exited training and no competing
conversion/export can launch. The source and optimizer files remain intact.
The separate result materializes all packed DiT and bundled Qwen projections
into decoded FP32 weights for a fresh Full/FP32 ReLoRA run; external Qwen stays
external. Optimized BF16 kernel math changes deliberately. A versioned receipt
records source hashes, original execution and converted targets, and flows
through generation metadata and later Full saves. Cancellation/failed writes
remove only the new worker's staging/published files. Schedule-Free y resolves a
verified published evaluation-x bundle for a fresh base, including already-floating
x. Both y/x and the manifest are hashed under separate namespaces; original
optimizer/run state stays intact and is not migrated. Direct CLI x inputs must
resolve to the same verified y. Frozen FP8 Full complements are decoded after
code/scale/function and ownership validation, with versioned FP8 lineage. See
`docs/audits/MOSS_IMAGE_MATERIALIZATION_2026_10.md` and
`docs/audits/MOSS_IMAGE_FP8_MATERIALIZATION_2026_10.md`.

Schedule-Free output carries `schedule-free-evaluation-v3` lineage and no active
Schedule-Free artifact declaration. Policy, source identity, model config,
step/epoch and tensor inventories are checked before conversion. A changed
source/manifest or unexpected bundle member prevents publication; output inside
that bundle is refused. See `docs/audits/MOSS_IMAGE_SF_MATERIALIZATION_2026_10.md`.

## Anima sampling shift

`anima_sample_timestep_shift` is a finite positive preview-only scalar, defaulted
centrally to3.0. YAML uses `sample.anima_timestep_shift`; the live sample-config
API accepts the same YAML key and revision guard, and on-demand sampling uses
the adopted value. See [contract](../../../docs/guides/ANIMA_SAMPLING_SHIFT.md).
Training noise distribution and optimizer epsilon are independent.

## Resume-state preservation and explicit epoch recovery

The shared trainer snapshots the complete state sidecar before restoring it and
before replacing an existing same-step sidecar. Content-addressed snapshots live
in `.resume_state_history` beside the source; identical bytes reuse one verified
file. Snapshot creation uses an atomic rename and fsync, and a write or checksum
failure refuses restoration/replacement. Model and optimizer weights are not
duplicated. These operations run at resume/save boundaries, outside the iteration
path. History remains protected until its recovery dependencies are reviewed.
The no-backward resume guard separately prevents interrupt/emergency handlers
from replacing a source bundle with unadmitted initialization state.

An operator may prepare an explicitly approved `data_epoch_restart` state-sidecar
receipt after loss of epoch-order metadata. This is not a REST request parameter
or an automatic fallback. Version 1 records `mode=new_data_epoch`, `from_step`,
`stop_step`, `seed` and a canonical SHA-256 `source_digest` over the entire state
excluding the request. The shared loader validates it before consuming it once.
Recovery keeps weights, optimizer/scheduler positions and exposure history while
rebuilding the data epoch from batch zero. Future saves carry an informational
`data_epoch_restart_receipt`, without rearming recovery. Admission requires the
existing policy, GAS/MNT one, and no pending gradients, ledger, packed/crop plan
or pending architecture runtime. An explicit configured stop target must match.
Unsupported cases fail; their ordinary strict admission remains unchanged.
