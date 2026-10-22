"""Persist every MOSS batch image with its own replay seeds."""
from copy import deepcopy
from pathlib import Path
from uuid import uuid4
import os

from PIL import Image
from config.settings import settings
from database.models import GeneratedImage
from utils.image_utils import (save_image_with_metadata, create_thumbnail,
    calculate_image_hash, extract_lora_names, encode_mask_to_base64)
from .generation_utils import create_db_image_record, prepare_params_for_db
from .generation_status import get_warnings, complete_generation


def finish_moss_generation(images, *, db, params, generation_type, generation_id,
                           model_info, lora_configs, skip_gallery, cancelled=None,
                           source_image=None, mask_image=None, vae_info=None):
    params = dict(params)
    if vae_info is not None:
        for key, value in zip(("vae_name", "vae_hash"), vae_info):
            if value:
                params[key] = value
    actual = params["moss_image_actual"]
    seeds, ancestral = actual["batch_seeds"], actual["ancestral_seeds"]
    if (model_info.get("type") != "moss_image" or not images
            or not all(isinstance(image, Image.Image) for image in images)
            or len(images) != len(seeds) or len(images) != len(ancestral)
            or params["seed"] != seeds[0] or params["ancestral_seed"] != ancestral[0]):
        raise ValueError("MOSS batch output disagrees with its generation receipt")
    from .quantized_gemm import report_quantized_gemm_outcome
    report_quantized_gemm_outcome(params.get("quantized_gemm_mode"), params.get("fp8_gemm"), "moss_image")
    warnings = get_warnings(generation_id)
    lora_names = extract_lora_names(lora_configs)
    source_hash = calculate_image_hash(source_image) if source_image is not None else None
    mask_data = encode_mask_to_base64(mask_image) if mask_image is not None else None
    files, filenames, records = [], [], []

    def check_cancel():
        if cancelled is not None and cancelled():
            raise RuntimeError("MOSS output save cancelled")

    check_cancel()
    try:
        for index, image in enumerate(images):
            check_cancel()
            filename = f"moss_{uuid4().hex}.png"
            item_params = {**params, "seed": seeds[index], "ancestral_seed": ancestral[index],
                "batch_size": 1, "width": image.width, "height": image.height,
                "moss_image_actual": {**deepcopy(actual), "batch_index": index,
                    "requested_batch_size": len(images)}}
            reference=item_params['moss_image_actual'].get('outpaint_reference')
            if isinstance(reference,dict):
                reference['image_index']=index
                reference['batch_applied']=reference['applied']
                reference['applied']=any(item.get('batch_index')==index and item.get('applied') for item in reference.get('items',[]))
            commitment=item_params['moss_image_actual'].get('commit_front')
            if isinstance(commitment,dict):
                commitment['image_index']=index
                commitment['batch_applied']=commitment['applied']
                commitment['applied']=any(item.get('batch_index')==index and item.get('applied') for item in commitment.get('items',[]))
            continuity=item_params['moss_image_actual'].get('outpaint_continuity')
            if isinstance(continuity,dict):
                continuity['image_index']=index
                continuity['batch_applied']=continuity['applied']
                continuity['applied']=any(item.get('batch_index')==index and item.get('applied') for item in continuity.get('items',[]))
            reconciliation=item_params['moss_image_actual'].get('outpaint_reconciliation')
            if isinstance(reconciliation,dict):
                reconciliation['image_index']=index
                reconciliation['batch_applied']=reconciliation['applied']
                hf=reconciliation.get('hf',{})
                if 'items' in hf:
                    hf['batch_applied']=hf['applied']
                    hf['applied']=any(item.get('batch_index')==index and item.get('applied') for item in hf['items'])
                reconciliation['applied']=any(item.get('batch_index')==index and item.get('applied') for item in reconciliation.get('items',[]))
            inloop = item_params["moss_image_actual"].get("postprocessing", {}).get("flatten_in_loop")
            if isinstance(inloop, dict):
                inloop["batch_applied"] = inloop["applied"]
                inloop["applied"] = any(item.get("applied") and item.get("batch_index") == index
                    for step in inloop.get("steps", []) for item in step.get("items", []))
                inloop["image_index"] = index
            boundary = item_params['moss_image_actual'].get('boundary_relaxation')
            if isinstance(boundary, dict):
                boundary['image_index'] = index
                boundary['batch_applied'] = boundary['applied']
                boundary['paste_applied'] = any(item.get('paste_applied') and item.get('batch_index') == index for item in boundary.get('items', []))
                boundary['applied'] = any(item.get('applied') and item.get('batch_index') == index for item in boundary.get('items', []))
            region=item_params['moss_image_actual'].get('regional_prompt')
            if isinstance(region,dict) and region.get('effective_method')=='attention':
                region['batch_applied']=region['applied']
                region['image_index']=index
                region['applied']=any(step.get('image_index')==index for step in region.get('stages',[]))
            seam = item_params["moss_image_actual"].get("seam_structure")
            if isinstance(seam, dict):
                seam["batch_applied"] = seam["applied"]
                seam["applied"] = any(item.get("applied") and item.get("batch_index") == index for item in seam.get("items", []))
                seam["image_index"] = index
            if warnings:
                item_params["effective_warnings"] = warnings
            path = Path(settings.outputs_dir) / filename
            if path.exists():
                raise FileExistsError("MOSS output filename collision")
            files.append(path)
            saved = save_image_with_metadata(image, item_params, generation_type,
                model_info=model_info, generation_id=generation_id, output_filename=filename)
            if saved != filename:
                raise ValueError("MOSS output filename changed during save")
            filenames.append(saved)
            if not skip_gallery:
                thumb_root = Path(settings.thumbnails_dir)
                thumbs = [thumb_root / filename, thumb_root / (Path(filename).stem + ".webp")]
                if any(thumb.exists() for thumb in thumbs):
                    raise FileExistsError("MOSS thumbnail filename collision")
                files.extend(thumbs)
                create_thumbnail(str(path))
                record = create_db_image_record(GeneratedImage, filename=saved,
                    params=prepare_params_for_db(item_params, calculate_image_hash),
                    actual_seed=seeds[index], generation_type=generation_type,
                    image_hash=calculate_image_hash(image), lora_names=lora_names,
                    model_name=os.path.basename(model_info.get("source") or ""),
                    model_hash=model_info.get("model_hash") or "", result_image=image,
                    source_image_hash=source_hash, mask_data_base64=mask_data)
                db.add(record)
                records.append(record)
        check_cancel()
        response = {"success": True, "actual_seed": seeds[0], "warnings": warnings}
        if skip_gallery:
            paths = [f"/outputs/{name}" for name in filenames]
            response.update(filename=filenames[0], image_path=paths[0],
                            filenames=filenames, image_paths=paths)
        else:
            db.flush()
            rows = [record.to_dict() for record in records]
            response.update(image=rows[0], images=rows)
            check_cancel()
            db.commit()
    except BaseException:
        try:
            if not skip_gallery:
                db.rollback()
        finally:
            for path in reversed(files):
                path.unlink(missing_ok=True)
        raise
    last_result = {"filename": filenames[0], "seed": seeds[0], "filenames": filenames}
    if records:
        last_result["image_id"] = response["image"]["id"]
    complete_generation(last_result, generation_id=generation_id)
    return response
