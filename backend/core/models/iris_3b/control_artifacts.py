"""Native Iris control artifacts; validate complete payloads before base/adapter mutation."""
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from core.rewiring.spec import canonical_json

METADATA_KEY = "sushi.iris.control"
ARTIFACT_TYPE = "iris_control_lllite"
STANDARD_ARTIFACT_TYPE = "iris_control_standard"
_STANDARD_ALGORITHM = "image_block_output_standard"
_FLOAT_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
_DIMENSIONS = {"input_channels", "conditioning_channels", "rank"}
TRAIN_TE_KEY = "sushi.iris.control.train_text_encoder"


def base_contract(model):
    from .control_network import target_projections
    from .partition_global import NAME
    summary = getattr(model, NAME, None)
    return dict(architecture="iris_3b", model=asdict(model.cfg),
                topology=deepcopy(getattr(model, "_residual_unet_spec", None)),
                global_summary=summary.metadata() if summary is not None else None,
                targets={name:layer.in_features for name,layer in target_projections(model).items()})


def validate_base(network, model):
    if canonical_json(network.base_contract) != canonical_json(base_contract(model)):
        raise ValueError("Iris control base configuration/topology/targets disagree")


def _counter(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"Iris control {name} requires a nonnegative integer")
    return value


def declaration(network, model, *, step, epoch):
    validate_base(network, model)
    from .standard_control import IrisStandardControl
    algorithm=_STANDARD_ALGORITHM if isinstance(network,IrisStandardControl) else "image_qkv_input_lllite"
    return dict(schema_version=1, algorithm=algorithm, base=deepcopy(network.base_contract),
                dimensions=deepcopy(network.control_dimensions),
                step=_counter(step,"step"),epoch=_counter(epoch,"epoch"))


def _object(pairs):
    result = {}
    for key,value in pairs:
        if key in result:raise ValueError("Iris control declaration has duplicate keys")
        result[key] = value
    return result


def _constant(value):
    raise ValueError("Iris control declaration contains a nonfinite JSON constant")


def _parse(metadata, model=None):
    if metadata.get("model_type") != "iris_3b" or metadata.get("artifact_type") not in (ARTIFACT_TYPE,STANDARD_ARTIFACT_TYPE):
        raise ValueError("Not a native Iris control artifact")
    raw = metadata.get(METADATA_KEY)
    if not isinstance(raw,str) or len(raw.encode("utf-8")) > 1024*1024:
        raise ValueError("Iris control declaration is missing or oversized")
    try:
        value = json.loads(raw,object_pairs_hook=_object,parse_constant=_constant)
    except (json.JSONDecodeError,RecursionError) as exc:
        raise ValueError("Invalid Iris control declaration") from exc
    if (not isinstance(value,dict) or set(value) != {"schema_version","algorithm","base","dimensions","step","epoch"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["algorithm"] not in ("image_qkv_input_lllite",_STANDARD_ALGORITHM)):
        raise ValueError("Unsupported Iris control declaration")
    standard=value["algorithm"]==_STANDARD_ALGORITHM
    if metadata["artifact_type"] != (STANDARD_ARTIFACT_TYPE if standard else ARTIFACT_TYPE):
        raise ValueError("Iris control algorithm and artifact type disagree")
    dims = value["dimensions"]
    dimension_keys={"input_channels","conditioning_channels"} if standard else _DIMENSIONS
    if (not isinstance(dims,dict) or set(dims) != dimension_keys
            or any(type(v) is not int or v < 1 for v in dims.values()) or dims["input_channels"] not in (3,4)):
        raise ValueError("Iris control declaration dimensions are invalid")
    _counter(value["step"],"step");_counter(value["epoch"],"epoch")
    if model is not None and canonical_json(value["base"]) != canonical_json(base_contract(model)):
        raise ValueError("Iris control artifact base configuration/topology/targets disagree")
    return value


def _finite_state(state, expected):
    if set(state) != set(expected):raise ValueError("Iris control payload tensor names disagree")
    dtypes = set()
    for name,tensor in state.items():
        if (tuple(tensor.shape) != tuple(expected[name].shape) or tensor.dtype not in _FLOAT_DTYPES.values()
                or not torch.isfinite(tensor).all()):
            raise ValueError(f"Iris control payload tensor shape/dtype/value disagrees: {name}")
        dtypes.add(tensor.dtype)
    if len(dtypes) != 1:raise ValueError("Iris control payload requires one floating parameter dtype")


def _template(model, spec):
    if spec["algorithm"]==_STANDARD_ALGORITHM:
        from .standard_control import IrisStandardControl
        return IrisStandardControl(model,**spec["dimensions"],init_from_base=False)
    from .control_network import IrisLLLiteControl
    return IrisLLLiteControl(model,**spec["dimensions"])


def _header(handle, model, dimensions=None):
    spec = _parse(handle.metadata() or {},model)
    from .conditioning_contract import read_contract,validate_model_conditioning
    conditioning=read_contract(handle.metadata() or {})
    validate_model_conditioning(model,conditioning)
    if dimensions is not None and canonical_json(spec["dimensions"]) != canonical_json(dimensions):
        raise ValueError("Iris control resume/pretrained dimensions cannot change")
    with torch.device("meta"):
        template = _template(model,spec)
    expected = template.state_dict()
    from .text_artifacts import validate_component_headers,PREFIX
    decoder_config=validate_component_headers(handle)
    train_te=(handle.metadata() or {}).get(TRAIN_TE_KEY)
    if train_te not in (None,"true","false") or train_te=="true" and decoder_config is None:
        raise ValueError("Invalid Iris Control trained-decoder ownership declaration")
    template._iris_control_train_text_encoder=None if train_te is None else train_te=="true"
    if conditioning is not None and decoder_config is not None:
        if (conditioning['dim']!=decoder_config['hidden_size']
                or any(layer>decoder_config['num_hidden_layers'] for layer in conditioning['hidden_layers'])):
            raise ValueError('Iris text conditioning and bundled decoder configuration disagree')
    from .reference_adapters import read,canonical,METADATA_KEY as REFERENCE_KEY
    reference=read(handle.metadata() or {})
    if reference is not None and (conditioning is None or canonical(reference["recipe"]["native_text"])!=canonical(conditioning)):
        raise ValueError("Iris reference Control caption contract disagrees")
    template._iris_reference_metadata=({} if reference is None else
        {REFERENCE_KEY:canonical(reference)})
    decoder_names={name for name in handle.keys() if name.startswith(PREFIX)}
    if set(handle.keys()) != set(expected)|decoder_names:
        raise ValueError("Iris control payload tensor names disagree")
    template._iris_text_decoder_config=decoder_config
    template._iris_text_conditioning_contract=conditioning
    dtypes=set()
    for name,tensor in expected.items():
        header = handle.get_slice(name)
        if tuple(header.get_shape()) != tuple(tensor.shape) or header.get_dtype() not in _FLOAT_DTYPES:
            raise ValueError(f"Iris control payload tensor header disagrees: {name}")
        dtypes.add(header.get_dtype())
    if len(dtypes)!=1:raise ValueError("Iris control payload requires one floating parameter dtype")
    return template,spec


def control_layers(spec):
    if spec["algorithm"] != _STANDARD_ALGORITHM:
        return list(spec["base"]["targets"])
    cfg=spec["base"]["model"]
    return [f"blocks.{i}" for i in range(cfg["depth"])] + [f"pixel_blocks.{i}" for i in range(cfg["pixel"]["depth"] if cfg["pixel"]["enabled"] else 0)]


def inspect_control(path, *, include_components=False):
    """Validate standalone declaration/tensor headers; loading also checks finite values."""
    from omegaconf import OmegaConf
    from .vendor.config import ModelConfig
    from .vendor.models import IrisDiT
    from .residual_unet import restore_topology
    from .partition_global import install
    with safe_open(str(path),framework="pt",device="cpu") as handle:
        spec=_parse(handle.metadata() or {})
        base=spec["base"]
        if (not isinstance(base,dict) or set(base)!={"architecture","model","topology","global_summary","targets"}
                or base["architecture"]!="iris_3b" or not isinstance(base["model"],dict)
                or not isinstance(base["targets"],dict) or not base["targets"]):
            raise ValueError("Iris control standalone base declaration is invalid")
        cfg=OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(ModelConfig),base["model"]))
        cfg.validate()
        if cfg.in_channels!=3:raise ValueError("Iris control base requires RGB channels")
        depth=cfg.depth+(cfg.pixel.depth if cfg.pixel.enabled else 0)
        if not depth<=len(base["targets"])<=3*depth:
            raise ValueError("Iris control target count disagrees with base depth")
        with torch.device("meta"):
            model=IrisDiT(cfg)
            if base["topology"] is not None:restore_topology(model,base["topology"])
            if base["global_summary"] is not None:install(model,base["global_summary"])
            template,validated=_header(handle,model)
        if include_components:
            return validated|{'has_text_encoder':template._iris_text_decoder_config is not None}
        return validated


def _read(path, model, dimensions=None):
    with safe_open(str(path),framework="pt",device="cpu") as handle:
        template,spec=_header(handle,model,dimensions)
        state = {name:handle.get_tensor(name) for name in template.state_dict()}
        from .text_artifacts import component,export_component,PREFIX
        decoder=component({name:handle.get_tensor(name) for name in handle.keys() if name.startswith(PREFIX)},
                          handle.metadata() or {})
        if decoder is not None:
            checked,_=export_component(decoder)
            template._iris_text_decoder_artifact=({name.removeprefix(PREFIX):tensor for name,tensor in checked.items()},decoder[1])
    _finite_state(state,template.state_dict())
    return template,state,spec


def save_control(network, model, path, *, step, epoch, text_decoder=None, text_conditioning=None, training_text_encoder=None, reference_metadata=None):
    spec = declaration(network,model,step=step,epoch=epoch)
    state = {name:value.detach().cpu().contiguous().clone() for name,value in network.state_dict().items()}
    with torch.device("meta"):
        expected = _template(model,spec).state_dict()
    _finite_state(state,expected)
    metadata = {"model_type":"iris_3b","artifact_type":STANDARD_ARTIFACT_TYPE if spec["algorithm"]==_STANDARD_ALGORITHM else ARTIFACT_TYPE,METADATA_KEY:canonical_json(spec)}
    if training_text_encoder is not None:
        if type(training_text_encoder) is not bool or training_text_encoder and text_decoder is None:
            raise ValueError("Invalid Iris Control trained-decoder ownership declaration")
        metadata[TRAIN_TE_KEY]="true" if training_text_encoder else "false"
    if text_conditioning is not None:
        from .conditioning_contract import METADATA_KEY as CONDITIONING_KEY,validate_contract,validate_model_conditioning
        text_conditioning=validate_contract(text_conditioning)
        validate_model_conditioning(model,text_conditioning)
        metadata[CONDITIONING_KEY]=canonical_json(text_conditioning)
    if text_decoder is not None:
        from .text_artifacts import export_component
        text_state,text_metadata=export_component(text_decoder)
        if text_conditioning is not None:
            config=text_decoder[1]
            if (text_conditioning['dim']!=config['hidden_size']
                    or any(layer>config['num_hidden_layers'] for layer in text_conditioning['hidden_layers'])):
                raise ValueError('Iris text conditioning and bundled decoder configuration disagree')
        state.update(text_state);metadata.update(text_metadata)
    if reference_metadata:
        from .reference_adapters import read,METADATA_KEY as REFERENCE_KEY,canonical
        reference=read(reference_metadata)
        if reference is None or text_conditioning is None or canonical(reference["recipe"]["native_text"])!=canonical(text_conditioning):
            raise ValueError("Iris reference Control caption contract disagrees")
        metadata[REFERENCE_KEY]=canonical(reference)
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary = tempfile.mkstemp(prefix="."+path.name+".",suffix=".tmp",dir=path.parent)
    os.close(fd)
    try:
        save_file(state,temporary,metadata=metadata)
        os.replace(temporary,path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return spec


def load_control(path, model, *, device, dtype, dimensions=None):
    if dtype not in _FLOAT_DTYPES.values():raise ValueError("Iris control load requires FP32/FP16/BF16")
    network,state,spec = _read(path,model,dimensions)
    converted = {name:value.to(device=device,dtype=dtype,copy=True) for name,value in state.items()}
    _finite_state(converted,network.state_dict())
    network.load_state_dict(converted,strict=True,assign=True)
    return network,spec


def restore_control(network, model, path, *, text_encoder=None, require_text_decoder=False, require_conditioning=False, reference_owner=None):
    validate_base(network,model)
    template,state,spec = _read(path,model,network.control_dimensions)
    expected = network.state_dict()
    _finite_state(state,expected)
    converted = {name:value.to(device=expected[name].device,dtype=expected[name].dtype) for name,value in state.items()}
    _finite_state(converted,expected)
    artifact=getattr(template,'_iris_text_decoder_artifact',None)
    if require_text_decoder and text_encoder is None:
        raise ValueError('Iris Control TE resume requires a matching text encoder')
    if require_text_decoder and artifact is None:
        raise ValueError('Iris Control TE resume requires its bundled trained decoder')
    from .conditioning_contract import validate_conditioning
    validate_conditioning(template,text_encoder,required=require_conditioning)
    from .reference_adapters import validate_resume
    if reference_owner is not None:validate_resume(reference_owner,template._iris_reference_metadata)
    prepared=None
    if text_encoder is not None and artifact is not None:
        from .text_artifacts import prepare_component
        prepared=prepare_component(text_encoder,artifact)
    network.load_state_dict(converted,strict=True)
    if prepared is not None:
        text_encoder.decoder.load_state_dict(prepared[0],strict=True)
        text_encoder._iris_decoder_checkpoint_identity=prepared[1]
    if artifact is None:
        network.__dict__.pop('_iris_text_decoder_artifact',None)
    else:
        network._iris_text_decoder_artifact=artifact
    network._iris_text_decoder_config=template._iris_text_decoder_config
    network._iris_text_conditioning_contract=template._iris_text_conditioning_contract
    network._iris_control_train_text_encoder=template._iris_control_train_text_encoder
    network._iris_reference_metadata=template._iris_reference_metadata
    return spec
