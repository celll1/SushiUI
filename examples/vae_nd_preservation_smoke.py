"""Small real CUDA forward/backward probes; does not start or alter training runs."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not args.execute:
        parser.error('--execute is required to use the GPU')
    import torch
    from core.rewiring.spec import build_spec,OPERATORS
    from core.rewiring.preservation import retire_teacher
    torch.set_num_threads(4)
    torch.manual_seed(781)
    report=dict(device=torch.cuda.get_device_name(),scope='tiny native models; no long-run quality claim',cases=[])
    for arch in ('anima','flux2'):
        for dtype in (torch.float32,torch.bfloat16):
            if arch=='anima':
                from core.models.anima.anima_models import Anima
                from core.models.anima.residual_unet import native_config,restore_topology
                from core.models.components.latent_adapter import ImageCodecContract,SpatialAlignmentPair,PairedSpatialCalibration
                from core.models.components.grid_transport import align_declaration,SpatialGridTransport
                from core.models.components.latent_adapter import backbone_width
                from core.models.components.latent_io import resize_latent_io,seed_passthrough_input
                from core.models.components.wiring import ANIMA_LATENT_IO
                def create():
                    return Anima(max_img_h=64,max_img_w=64,max_frames=1,in_channels=4,out_channels=4,
                        model_channels=48,num_blocks=6,num_heads=4,mlp_ratio=1.,crossattn_emb_channels=16,
                        use_adaln_lora=True,adaln_lora_dim=8,use_llm_adapter=False)
                model=create()
                with torch.no_grad():
                    for p in model.parameters():
                        if p.ndim>=2:p.normal_(0,.04)
                declaration=ImageCodecContract(16,16,4,'identity',1,3).declaration(
                    source='synthetic',source_identity='source',target_identity='target',old_channels=4,old_scale=8)
                declaration=align_declaration(declaration,{})
                resize_latent_io(model,ANIMA_LATENT_IO,backbone_width(declaration))
                seed_passthrough_input(model.x_embedder.proj[1],ANIMA_LATENT_IO,declaration)
                pair=SpatialAlignmentPair(declaration)
                fit=PairedSpatialCalibration(pair,ridge=.01)
                view=SpatialGridTransport.from_declaration(declaration['grid_transport'])
                for _ in range(2):
                    clean=view.encode(torch.randn(1,16,16,24))
                    fit.add(clean,clean)
                fit.finish()
                model.vae_latent_bridge=pair
                model.to(device='cuda',dtype=dtype).eval()
                x=view.encode(torch.randn(1,16,16,24,device='cuda',dtype=dtype))[:,:,None]
                text=torch.randn(1,5,16,device='cuda',dtype=dtype)
                time=torch.tensor([.6],device='cuda',dtype=dtype)
                padding=torch.zeros(1,1,32,48,device='cuda',dtype=dtype)
                def forward(current):return current(x,time,text,padding_mask=padding)
                streams=[dict(name='main',block_count=6)]
                regions=[dict(id='middle',stream='main',parent=None,start_block=1,end_block=5,
                    down_factor=[2,2],**dict(OPERATORS,up='nearest',position_policy='parent_average'))]
                blocks=model.blocks
            else:
                from diffusers import Flux2Transformer2DModel
                from core.models.flux2.residual_unet import native_config,restore_topology
                def create():
                    return Flux2Transformer2DModel(num_layers=3,num_single_layers=7,in_channels=16,
                        num_attention_heads=4,attention_head_dim=8,axes_dims_rope=(2,2,2,2),
                        joint_attention_dim=16,timestep_guidance_channels=8,mlp_ratio=1,guidance_embeds=True)
                model=create().to(device='cuda',dtype=dtype).eval()
                x=torch.randn(1,16*24,16,device='cuda',dtype=dtype)
                text=torch.randn(1,5,16,device='cuda',dtype=dtype)
                time=torch.tensor([.6],device='cuda')
                ids=torch.zeros(16*24,4,device='cuda')
                ids[:,1]=torch.arange(16,device='cuda').repeat_interleave(24)
                ids[:,2]=torch.arange(24,device='cuda').repeat(16)
                ids[:,3]=torch.arange(16*24,device='cuda')
                txt_ids=torch.zeros(5,4,device='cuda');txt_ids[:,3]=torch.arange(5,device='cuda')
                def forward(current):
                    return current(hidden_states=x,encoder_hidden_states=text,timestep=time,
                        guidance=torch.tensor([3.5],device='cuda'),img_ids=ids,txt_ids=txt_ids,return_dict=False)[0]
                streams=[dict(name='double',block_count=3),dict(name='single',block_count=7)]
                regions=[dict(id='middle',stream='single',parent=None,start_block=1,end_block=6,
                    down_factor=[2,2],**dict(OPERATORS,up='nearest'))]
                blocks=[*model.transformer_blocks,*model.single_transformer_blocks]
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():baseline=forward(model)
            spec=build_spec(arch,streams,regions,native_config(model),preserve_output='gated_teacher_v1')
            restore_topology(model,spec)
            with torch.no_grad():protected=forward(model)
            difference=float((protected.float()-baseline.float()).abs().max())
            torch.testing.assert_close(protected,baseline,atol=2e-5 if dtype==torch.float32 else .003,rtol=1e-4 if dtype==torch.float32 else .01)
            model.train().requires_grad_(True)
            model.enable_gradient_checkpointing()
            optimizer=torch.optim.SGD(model.parameters(),lr=1e-3)
            loss=(forward(model).float()-torch.randn_like(protected).float()).square().mean()
            loss.backward()
            gate=model.rewiring_preservation.regions['middle'].gate
            gradient=float(gate.grad)
            assert torch.isfinite(gate.grad)
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step();optimizer.zero_grad(set_to_none=True)
            model.eval()
            with torch.no_grad():updated=forward(model)
            state={name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
            restored=create()
            if arch=='anima':
                resize_latent_io(restored,ANIMA_LATENT_IO,backbone_width(declaration))
                restored.vae_latent_bridge=SpatialAlignmentPair(declaration)
            restore_topology(restored,spec)
            restored.to(dtype=dtype)
            restored.load_state_dict(state,strict=True)
            restored.to('cuda').eval()
            with torch.no_grad():roundtrip=forward(restored)
            torch.testing.assert_close(roundtrip,updated,rtol=0,atol=0)
            peak=torch.cuda.max_memory_allocated()
            retire_teacher(model)
            calls=[]
            hooks=[block.register_forward_pre_hook(lambda module,inputs:calls.append(int(inputs[0].shape[2]*inputs[0].shape[3] if arch=='anima' else inputs[0].shape[1]))) for block in blocks]
            with torch.no_grad():coarse=forward(model)
            for hook in hooks:hook.remove()
            assert len(calls)==sum(s['block_count'] for s in streams)
            report['cases'].append(dict(architecture=arch,dtype=str(dtype),source_tokens=384,hidden_width=48 if arch=='anima' else 32,
                gradient_checkpointing=True,
                initial_max_abs_difference=difference,loss=float(loss.detach()),gate_gradient=gradient,
                updated_roundtrip_mse=float((roundtrip.float()-updated.float()).square().mean()),
                retired_teacher_block_calls=len(calls),retired_attention_tokens=calls,peak_allocated_bytes=peak))
            del optimizer,model,restored,state,loss,baseline,protected,updated,roundtrip,coarse
            torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
