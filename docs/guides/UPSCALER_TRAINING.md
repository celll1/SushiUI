# Edge SR training and inference

Distributed checkpoints use the common filename pattern `EdgeSR-vN.edgesr.safetensors`. The original local filenames also resolve in generation and as initial training weights. For v3, place the published v2 checkpoint in the same directory. The loader accepts either the published or original v2 filename and verifies the expected hash. Versions 2 and 4 share the same architecture. Version 1 uses a residual CNN, and version 3 supplies a texture delta for version 2.

In **Training → Upscaler Training**, select one or more registered image datasets. Select **Train from scratch** or an existing Edge SR checkpoint under **Initial model**. A run reports optimizer steps, loss, image reads and unreadable files. Stop finishes the current batch. Completed runs, and deliberately stopped runs with at least one update, publish a new `.edgesr.safetensors` file in `models/upscalers/`. Selecting it as an initial model starts a fresh optimizer. The parent weights remain reusable.

In **Generate → Upscale**, choose **Edge SR (trained residual CNN)**, the model and a scale from 1 to 8. Balanced v1 repeats a native 2× stage. Context v2 uses a native 4× prior, with a 2× output head for smaller targets and the final 4× → 8× step. Intermediate scales use Lanczos to reach the exact rounded target. A scale of one preserves the RGB input. Set tile size in input pixels. Each tile gets the network's full receptive field and contributes its valid center to the output. Zero runs a whole stage at once and requires more GPU memory.

## Balanced v1 training

Edge SR checkpoints written by the trainer include a JSON `training` field in the safetensors metadata. It records the parent, optimizer steps, seed, learning rate, indexed still-image count, successful source reads, distinct decoded and sampled item IDs (counts only), and patches actually used. For the rotating pool, read-pass equivalents are successful reads divided by indexed stills in each dataset. A finite shuffled-subset experiment can report completed epochs directly.

Training constructs aligned LR/HR pairs from original images. Random crops, flips and rotations preserve registration. Bicubic, Lanczos, area and antialiased bilinear reductions expose different edge profiles. The network predicts a residual over bicubic from low-resolution RGB features. Pixel shuffle places four RGB predictions at the appropriate subpixel phases. Each RGB channel's local range gates the correction and bounds the result. A constant neighborhood therefore stays constant for any trained weights.

The loss is mean absolute RGB error plus 0.18 times the sum of horizontal and vertical first-difference errors. Training includes two- and three-stage rollouts so later stages see the model's own predictions. The architecture can reconstruct supported fine structure with no diffusion pipeline, prompt, random inference noise or discriminator. Missing strokes and fine texture can still merge when their evidence disappears in the input.

Each selected dataset receives equal sampling turns. Its indexed IDs are shuffled without replacement per pass. Readable still images participate regardless of tags, captions or ratings. The trainer counts unreadable sources and skips audio/video rows. A bounded patch pool amortizes image decoding. A step budget samples from this population; it does not imply a complete epoch over a large registry.

## Context v2 training and inference

Select **EdgeSR-Context-v2.edgesr.safetensors** in the generation panel for perceptual upscaling. Under **Initial model**, selecting this checkpoint enables perceptual fine-tuning. **Train from scratch** builds the Balanced architecture. Both models use the same dataset sampling policy.

Context v2 computes one 96×96 RGB overview from the complete low-resolution input. The encoder pools features over a 2×2 grid and produces a shared appearance vector. Every tile and stage receives the same vector. Local RGB features modulate the balance between a frozen Balanced reconstruction and the frozen native 4× RealESRGAN x4plus anime 6B prior. A trainable head also predicts subpixel color corrections. Local phase centering suppresses regular grids, and a low-frequency correction limits drift from the reconstruction. Inference is deterministic and needs only the single checkpoint.

Training reduces the complete source before selecting aligned 160×160 target crops. The patch and overview share the reduction kernel, rotation and reflection. The loss combines AlexNet LPIPS, local high-frequency energy, a low-resolution consistency term and a weaker RGB error. The intermediate stage also receives supervision at 8×. The initial training run used weak illustration/photo labels at the dataset level. Fine-tuning through the UI needs only images. Training needs the `lpips` package and the pretrained Torchvision AlexNet weights.

The installed FP32 checkpoint contains 5,446,113 parameters (21,811,588 bytes or 20.8 MiB). Of these, 83,346 were updated in 3,600 initial steps and 1,600 additional steps with phase centering enabled. The two frozen upscalers are embedded in the checkpoint. Photo texture synthesis therefore depends partly on the coverage of the illustration-oriented prior.

### Context v2 measurements

The final comparison used 18 illustrations and 18 photographs with verified general ratings. The four evaluation datasets were separate from Edge SR training. Exact file duplicates from the recorded training inputs and earlier evaluation sets were excluded by SHA-256. Each source was reduced to a longest side of at most 960 pixels before creating aligned 4× and 8× Lanczos inputs. One detailed crop per image was selected using the reference alone. Both scales used the same crop. RealESRGAN used its native 4× output and the SushiUI Lanczos finish at 8×.

| Method | 4× VGG-LPIPS ↓ | 4× edge F1 ↑ | 8× VGG-LPIPS ↓ | 8× edge F1 ↑ | 8× LR round-trip error ↓ |
|---|---:|---:|---:|---:|---:|
| Lanczos | 0.3245 | 0.8108 | 0.4912 | 0.4482 | 2.83 |
| RealESRGAN x4plus anime 6B | 0.2867 | 0.8739 | 0.4213 | 0.7582 | 9.37 |
| Edge SR Balanced v1 | 0.2583 | 0.8744 | 0.4297 | 0.6675 | 2.37 |
| Edge SR Context v2 | 0.2452 | 0.8708 | 0.3894 | 0.7258 | 3.28 |

VGG-LPIPS uses a different feature extractor from the AlexNet training loss. Edge F1 measures Canny precision and recall within two output pixels. Round-trip error is mean absolute RGB difference on the 0–255 scale after Lanczos reduction back to the input. These metrics quantify different aspects of the output. They do not identify the original number of strokes or establish a human preference.

Replacing each image's global appearance vector with the evaluation-set mean kept the local input, weights and tiling identical. At 8×, using the true scene vector improved illustration LPIPS from 0.3836 to 0.3786. Photographic LPIPS moved from 0.3941 to 0.4002. Across both domains, false edges in near-flat reference areas fell from 0.200% to 0.126%. Scene conditioning changed rendering in a controlled cross-domain swap, with mixed effects on the held-out averages.

On an RTX 6000 Ada with 256-pixel tiles, a synthetic 960×540 image took 1.89 s at 4× (3840×2160, 1,463 MiB peak PyTorch allocation) and 26.81 s at 8× (7680×4320, 1,676 MiB). These single-run timings include loading the upscaler and assembling the canvas, before PNG encoding. On a separate seam test, tiled and whole-frame results differed by at most one 8-bit level. The live generation API returned pixel-identical results to direct inference at 2.75×, 4× and 8× on a synthetic line drawing.

## Texture v3

Select **EdgeSR-Texture-v3.edgesr.safetensors** in the Edge SR picker. Keep the original **EdgeSR-Context-v2.edgesr.safetensors** alongside the delta. The loader verifies its SHA-256. Copy the two files together when moving the model. Texture v3 uses the v2 reconstruction up to 4×. Above 4× it introduces learned luminance texture progressively, reaching its calibrated strength at 8×. A high-confidence illustration uses the v2 reconstruction throughout.

The layer estimates texture direction from the original LR pixels, using local gradient moments and the existing full-frame scene embedding. A small CNN estimates directional and fine-grain amplitudes. Two reproducible fields anchored to output coordinates provide candidate detail. This can suggest strands or other oriented texture whose exact position was lost in reduction. Detail is added only at the final enlargement stage. The user-facing trainer can fine-tune the texture layer from registered images at 8×.

For the delivered delta, 3,072 distinct source files from eight registered datasets were selected after SHA-256 deduplication. There were 1,792 portraits from three photographic datasets, 1,024 illustrations from four datasets and 256 items from a mixed dataset. Two training phases each traversed the entire selected subset twice. Total exposure was **12,288 source-image presentations, 24,576 patches and 1,536 optimizer steps**. Each step used eight sources with two 128×128 targets per source. The second phase trained specifically on 8×. The two AdamW runs started at 0.001 and 0.0005. The frozen v2 backbone retained its earlier training. Only 13,250 parameters were updated.

Full-frame evaluation uses a known Lanczos reduction so a reference exists for every output pixel. Spatial VGG-LPIPS is accumulated over all pixels using 384-pixel windows and a 32-pixel halo. Other measures include luminance high-frequency energy error, Canny edge F1 within two output pixels, false edges in near-flat reference regions and input round-trip MAE. A matched 256×256 detail view is included for native-pixel inspection. A test on an unresized photograph separately checks the deployment path at its original input dimensions.

The installed delta is 56,048 bytes. An output gain of 0.45 was selected on the earlier photographic example and a separate 12-frame development set. The final comparison used 18 different photographic and 18 different illustrated frames, resized to a longest side of at most 960 pixels before degradation. Exact file duplicates of the recorded local training and development images were excluded.

| 8× full frame, mean per image | Texture error ↓ (v2 → v3) | Edge F1 ↑ (v2 → v3) | VGG-LPIPS ↓ (v2 → v3) |
|---|---:|---:|---:|
| Photographs | 0.582 → 0.499 | 0.641 → 0.654 | 0.360 → 0.366 |
| Illustrations | 0.484 → 0.455 | 0.771 → 0.776 | 0.298 → 0.308 |

Photo texture error improved on all 18 frames and photographic LPIPS improved on eight. Nine of the 18 illustrations were pixel-identical at 8×. All 36 frames were pixel-identical at 4×. On the separate native-input test, 1024×678 produced 8192×5424 at 8×. RGB round-trip MAE was 0.210 for v2 and 0.211 for v3 on the 0–255 scale. The higher-resolution original for that last test is unknown.

### Detail preservation at 4× and 8×

Run the upscaler on the complete input before taking any measurement or display crop. Keep one set of coordinates for all methods. Select probe locations on the source before inspecting the outputs.

| Evaluation | Input to the upscaler | Source for the measurements | Question |
|---|---|---|---|
| Paired reconstruction | Known reduction of a held-out original | Original at output resolution | Which fine structures survived at the correct positions? |
| Native enlargement | Original at its stored dimensions | The same image at input resolution | Which visible structures moved, merged, became jagged, or acquired extra oscillations? |

The command prints JSON and runs entirely with the checkout's existing numerical libraries.

```powershell
venv/Scripts/python.exe tools/sr_detail_metrics.py paired teacher.png output.png
venv/Scripts/python.exe tools/sr_detail_metrics.py native input.png output.png
```

Both modes sample profiles across the image on a 24-pixel grid. At each site, four directions and both luminance polarities compete for a profile with at least two distinct peaks. The same prominence threshold applies to source and candidate. Ordered one-to-one matches yield recall of source peaks and precision of output peaks on the selected sections. Matching tolerances are 1.5 teacher pixels for reconstruction and 0.75 input pixels for native enlargement. Report coverage, including images with no qualifying sections. Average the measurements per image before summarizing each domain and scale.

For paired measurements, optional `--annotations regions.json` adds per-glyph boundary F1, retention of an annotated enclosed hole across luminance thresholds, and preservation of separate strokes on fixed cross-sections. The JSON is an array of regions. Each has a unique `name` and a full-frame `box` in Pillow coordinates. Within each region, supply `glyphs` (glyph boxes), `counter` (a box and center), or `segments` (start/end point pairs, with an optional expected `count` per segment). All inner coordinates are relative to the region. Select dark-on-light annotated regions with clear contrast. OCR exact match and character error rate are additional checks when the recognizer reads the teacher correctly. Keep private annotations and transcriptions with the local evidence.

Native enlargement also measures half-contrast contour displacement, 10–90% transition width relative to the input, luminance reversals, and variation in contour displacement across neighboring parallel profiles. A rise in the last measure flags local irregularity. Missing crossings and missing widths have explicit counts. On flat input patches with 7×7 luminance range at most four levels, the output's central patch is tested for a 5th–95th percentile spread above eight levels. RGB round-trip error tracks large-scale consistency. The width ratio depends on the input sampling and edge profile. The native comparison has no target value for plausible new texture between input pixels.

Inspect fine structure at output pixel size with the input and scene in view. Hide method names and vary their order. Judge continuity, separation and consistency with the surrounding material, allowing ties and insufficient evidence. Keep this judgment alongside the measurements. A combined quality rank would require calibration against independent human comparisons. Keep development sources and the next acceptance split separate, including crops of the same original.

A pilot used three registered photographs and three illustrations after excluding exact file duplicates of the recorded training inputs. For the paired test, the original lost at most seven pixels at the right and bottom edges to align both Lanczos reductions. For the native test, all six originals were enlarged at their stored dimensions. Each cell below gives mean per-image recall of repeated luminance peaks at 4× and 8×, respectively.

| Condition | Lanczos | Context v2 | Texture v3 |
|---|---:|---:|---:|
| Paired, photographs | 11.4% / 2.1% | 19.6% / 5.9% | 19.6% / 5.4% |
| Paired, illustrations | 26.6% / 2.4% | 44.5% / 12.9% | 44.5% / 14.0% |
| Native, photographs | 91.0% / 92.6% | 83.6% / 81.1% | 83.6% / 81.6% |
| Native, illustrations | 83.5% / 83.2% | 76.0% / 73.4% | 76.0% / 72.2% |

The native test covered 692 isolated edges and 863 flat patches. At 8×, Texture v3's mean per-image median edge width was 0.73 times the source width in photographs and 0.45 in illustrations. All flat patches stayed below or at the eight-level threshold. The synthetic regression checks cover stroke deletion and infill, small translations, excessive blur, sharpening, stair steps and false texture. Human preference and generalization to other subject matter remain uncalibrated.

## Broad v4

Select **EdgeSR-Broad-v4.edgesr.safetensors** under **Generate → Upscale → Edge SR**. This standalone 5,446,113-parameter checkpoint continues Context v2. It uses the full-image scene encoder, the local feature and detail heads, and fine-tunes four convolutions in the reconstruction prior. Together these accounted for 195,861 changed parameters. The texture-only v3 delta is a separate model. The existing Context checkpoint loader reads v4 and the production upscaler was exercised at 4× and 8×.

All registered primary still-image datasets were eligible, including primary images in reference records. Of 28 indexed datasets, 27 contributed images. The remaining registration had no accessible source files. Within the step budget the sampler gave approximately 30% of presentations to the three photographic collections and weighted datasets within each group by the square root of their indexed size. It shuffled item IDs without replacement and deduplicated by source file SHA-256. Training had no evaluation exclusions. The sampler used registered originals in place.

| Additional training from Context v2 | Measured value |
|---|---:|
| Indexed still records | 3,980,276 |
| Distinct image files / total presentations / training patches | 16,384 / 16,384 / 16,384 |
| Passes over files used / fraction of indexed records | 1 / 0.412% |
| Optimizer updates / images per update | 2,048 / 8 |
| Paired 4× / 8× presentations | 6,144 / 6,144 |
| Native-input 4× / 8× presentations | 2,048 / 2,048 |
| Training time, excluding setup and serialization | 238.6 s |

The paired objective used a 160-pixel target, a thumbnail of the complete reduced image, mixed reduction kernels and occasional mild JPEG compression. In addition to perceptual and color terms, it compared signed average gradients and local gradient magnitudes with the original. The native-input objective used the original at its stored resolution and constrained the reconstructed color and gradients when read back at input resolution. AdamW used initial target learning rates of 0.00008 for the context and local heads and 0.000016 for the prior convolutions, with a 48-update warmup and cosine decay. The file embeds per-dataset counts, scale counts, optimizer settings, seed and parent hash in its safetensors metadata.

The same six full-frame examples used for the v3 pilot were compared after training. A post-run SHA-256 check found zero exact matches with this run's presentations. For 8× restoration after a known reduction, repeated-peak recall increased from 5.4% to 11.7% in the three photographs and from 14.0% to 20.6% in the three illustrations. For native inputs, 8× retention moved from 81.6% to 83.4% and from 72.2% to 74.0%, respectively. Native 8× peak precision fell from 85.2% to 80.7% in photographs and from 88.5% to 86.4% in illustrations. At native 4×, retention moved from 83.6% to 84.0% and from 76.0% to 75.8%. Increased fine contrast was visible around some illustrated contours.

## Balanced v1 measurements

The installed checkpoint uses 64 feature channels and 12 residual blocks, **894,988 parameters** and **3,584,592 bytes** in FP32 safetensors. The 48-channel, eight-block candidate has 339,084 parameters. With the same 612 source reads, seed and 1,800 updates, the larger candidate improved tuning PSNR at 2×, 4× and 8×. A further 8,500 steps included Lanczos reductions and used fresh sampling and optimizer state. Together the two training phases read 3,440 distinct source paths from photographic and illustration datasets.

Multiplying both the final convolution weights and its bias adjusts only the learned correction. We compared gains against the same original crops, inspected edge transitions, then fixed the final gain at 0.9 before opening the test split. On the 4× tuning set this gave 30.84 dB and an edge-gradient error of 16.52, against 30.71 dB and 16.66 at gain 1.0. Gain 0.8 slightly improved PSNR further but increased the flat-region false-edge rate. The installed weights already contain the selected gain.

The table reports mean RGB PSNR (dB) on **30 separate held-out images**, with one aligned crop per image and a balanced mixture of bicubic, Lanczos and box reductions. The 30 tuning images were separate. Dataset ratings and source paths were checked before evaluation. Exact training-file duplicates were rejected by SHA-256. All engines received the same input at each scale. A four-pixel border was excluded. These results measure reconstruction after known reductions.

| Scale | Bicubic | Lanczos | RealESRGAN x4plus anime 6B | Edge SR Balanced v1 |
|---|---:|---:|---:|---:|
| 2× | 32.62 | 33.23 | 27.80 | **35.68** |
| 4× | 27.32 | 27.65 | 24.53 | **29.89** |
| 8× | 23.67 | 23.87 | 21.72 | **25.43** |

At non-native 1.5×, 3× and 6× scales, the same test protocol yielded 37.05, 32.05 and 27.15 dB, respectively, versus 35.41, 29.68 and 25.28 dB with Lanczos. At 1.5×, RealESRGAN gave fewer false edges than Edge SR (0.45% vs. 0.67%). The live generation API also returned the expected 443×272 canvas from a 161×99 input at 2.75×.

At 4×, mean luminance-gradient error on strong reference edges was 16.91 for Edge SR, 21.77 for Lanczos and 25.08 for RealESRGAN. Among near-flat reference pixels, respectively 0.52%, 2.81% and 1.14% acquired a strong gradient. The metric uses 8-bit luminance, gradient magnitude above 12 for reference edges, below 1 for flat pixels, and above 8 for new edges. An illustrated crop showed more reference-consistent color boundaries with Edge SR; very fine interior lines were still lost at 4×.

Native-resolution tests covered one photographic and one illustrated source at each output size. We compared aligned full RGB frames to their original pixels. Edge SR had higher PSNR than both Lanczos and the installed RealESRGAN in all eight comparisons. Individual edge metrics varied, including one 8K illustration where RealESRGAN had a slightly lower strong-edge gradient error. On an RTX 6000 Ada, the Edge SR call with 256-pixel tiles took 0.20–0.46 s for 3840×2160 (2× and 4×) and 1.04–1.20 s for 7680×4320 (4× and 8×). Times include loading weights, computation and host assembly, before PNG encoding. PyTorch peak allocated GPU memory was 142–145 MiB. Results do not measure arbitrary source degradation. The RTX VSR runtime failed effect initialization locally; diffusion quality depends on the chosen image model and denoising settings.

## API

- `GET /api/v1/schema/upscaler-training-defaults` returns the training settings.
- `POST /api/v1/upscaler-training/run` starts one run from `dataset_ids`, optionally setting `steps`, `learning_rate`, `seed` and `initial_model`.
- `GET /api/v1/upscaler-training/run` returns the latest run. `POST /api/v1/upscaler-training/run/{run_id}/stop` targets that specific run.
- `GET /api/v1/models/upscalers` discovers weights. `POST /api/v1/generate/upscale` takes the image, `upscaler_backend=edge_sr`, published model filename, scale and optional tile size as multipart form data.
