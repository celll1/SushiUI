"""Anima callbacks for stagewise hybrid hidden streams."""
from core.rewiring.stagewise import StagewiseGraph
from .stagewise_overlap import FineOverlap


class ImageGraph:
    def __init__(self, model, hidden, embedding, text, attention, use_fp32, rotary, adaln,
                 boxes, *, fps=None, handoff=False, cancelled=None):
        self.model, self.use_fp32 = model, use_fp32
        self.graph = hidden_graph(model, hidden, embedding, text, attention, use_fp32,
                                  rotary, adaln, boxes, fps=fps, handoff=handoff,cancelled=cancelled)

    def predict(self, index, *, rows=None):
        def finish(value, box, conditions):
            time, _, modulation = conditions
            output = self.model.final_layer(value[:, None], time,
                adaln_lora_B_T_3D=modulation, use_fp32=self.use_fp32)
            return self.model.unpatchify(output).squeeze(2)
        return self.graph.suffix(index, finish, rows=rows)

    def backward_tile(self, index, loss):
        self.graph.backward_tile(index, loss)

    def finish_backward(self):
        self.graph.finish_backward()


def hidden_graph(model, hidden, embedding, text, attention, use_fp32, rotary, adaln,
                 boxes, *, fps=None, handoff=False,cancelled=None):
    from .partition import region_rotary
    from .token_lift import pool_rotary
    from .residual_unet import validate_topology_identity
    spec = validate_topology_identity(model._residual_unet_spec, model)
    if (getattr(model, '_block_offloader', None) is not None
            or any(getattr(model, name, None) is not None for name in
                   ('_fbcache', '_tread_config', '_blockskip_config', '_block_skip_config', '_repa_tap_depth'))):
        raise ValueError('Stagewise Anima requires uncached ordinary block execution')
    height, width = hidden.shape[2:4]
    channels = hidden.shape[-1]

    def callbacks(conditions, box):
        time, caption, modulation = conditions
        batch = time.shape[0]
        if box is None:
            h, w, current = height, width, rotary
        else:
            h, w = box.height, box.width
            current = region_rotary(model.pos_embedder, hidden[:, :, box.top:box.bottom, box.left:box.right], box, fps=fps)

        def execute(index, value, context):
            if cancelled is not None:
                cancelled()
            rope, th, tw = context
            from core.inference.partition_context import spatial_execution
            from core.training.partition import PartitionBox
            active_box=PartitionBox(0,0,height,width) if box is None else box
            with spatial_execution(active_box,th,tw):
                result = model.blocks[index](value.reshape(batch, 1, th, tw, channels),
                    time, caption, attention, use_fp32, rope_emb_L_1_1_D=rope,
                    adaln_lora_B_T_3D=modulation, extra_per_block_pos_emb=None,
                    operator_origin=(0, 0) if box is None else (box.top, box.left))
            return result.reshape(batch, th*tw, channels)

        def coarse(context, value, th, tw, prefix, *, region=None):
            if region is not None and region['position_policy'] == 'parent_average':
                parent, ph, pw = context
                return pool_rotary(parent, ph, pw, th, tw), th, tw
            grid = value.reshape(batch, 1, th, tw, channels)
            return model.pos_embedder(grid, fps=fps), th, tw

        return (current, h, w), execute, coarse

    overlap = boxes if isinstance(boxes, FineOverlap) else None
    return StagewiseGraph(model, hidden[:, 0], (embedding, text, adaln),
                          overlap.cores if overlap is not None else boxes, callbacks,
                          handoff=handoff, overlap=overlap)
