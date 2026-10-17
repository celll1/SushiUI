"""Actual tiny MOSS production generation with immutable block streaming."""
import argparse,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Requires 8 GiB free CUDA memory')
    torch.set_num_threads(1)
    import moss_image_generation_offload_test as tests
    tests.test_production_streaming_matches_resident_with_lora_control_and_cfg.__defaults__=(True,)
    tests.test_streaming_cancellation_and_forward_error_restore_next_generation.__defaults__=(True,)
    tests.test_saved_aligned_codec_streaming.__defaults__=(True,)
    tests.test_lora_installed_gate_structure_streams_and_restores.__defaults__=(True,)
    import core.models.moss_image.block_offload as port
    original=port.setup_generation_block_swap;conductors=[]
    def capture(model,settings,device):
        conductor=original(model,settings,device)
        if conductor is not None:
            assert all(value.is_cpu for planes in conductor.store.masters.values() for value in planes.values())
            if settings['use_pinned_memory']:assert all(value.is_pinned() for planes in conductor.store.masters.values() for value in planes.values())
            conductors.append(conductor)
        return conductor
    port.setup_generation_block_swap=capture
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    result=pytest.main(['-q',str(root/'backend/tests/moss_image_generation_offload_test.py'),str(root/'backend/tests/moss_image_parent_context_test.py'),'-x'])
    assert all(conductor._closed and not conductor.hook_handles for conductor in conductors)
    receipt=dict(scope='tiny actual MOSS/Qwen/Flux2 production txt2img/img2img/inpaint/outpaint, native/gated/parent/plain-hybrid/parent-hybrid/ConvRot, LoRA+Control+CFG/SLG, immutable streaming/resident parity, pinned/ring1/2, exception/cancellation rollback; not official-weight acceptance',
        pytest_exit=result,conductors=len(conductors),seconds=time.monotonic()-started,
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True);sys.exit(result)


if __name__=='__main__':main()
