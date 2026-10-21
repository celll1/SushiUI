"""Request-scoped block compilation with eager structural and residency control."""
from api.param_defaults import GENERATION_DEFAULTS as D


def enabled(values):
    value=values.get('use_torch_compile',D['use_torch_compile'])
    if type(value) is not bool:raise ValueError('MOSS use_torch_compile must be boolean')
    return value


def describe(active):
    return dict(enabled=active,applied=False,scope='caption-and-joint-blocks',mode='default',
        dynamic=None,cuda_graphs=False,weight_freezing=False,blocks={},restored=True)


class GenerationCompile:
    def __init__(self,model,record,warn):
        from .training_compile import _install
        from .vendor.pipeline_moss_image import _Block,_TextBlock
        from core.models.components.local_refiner import LocalBlock
        self.record=record;self.originals=[]
        blocks=[(path,module) for path,module in model.named_modules() if type(module) in (_Block,_TextBlock,LocalBlock)]
        if not blocks:raise ValueError('MOSS generation compile found no native caption/joint blocks')
        if any(type(module) is LocalBlock for _,module in blocks):
            record['scope']='caption-joint-and-local-refiner-blocks'
        try:
            for path,module in blocks:
                self.originals.append((module,'forward' in module.__dict__,module.__dict__.get('forward')))
                entry=record['blocks'][path]=dict(status='pending',executed_calls=0)
                def replace(forward,module=module,entry=entry):
                    def tracked(*args,**kwargs):
                        result=forward(*args,**kwargs)
                        if entry['status']=='executed':entry['executed_calls']+=1
                        return result
                    module.forward=tracked
                # Adapter windows and streamed storage must never freeze into a graph.
                _install(module,'default',None,entry,
                    lambda message,path=path:warn(f'{path}: {message}','moss_compile_fallback'),streamed=True,replace=replace)
            record['restored']=False
        except BaseException:
            self.close();raise

    def close(self):
        for module,owned,original in reversed(self.originals):
            if owned:module.forward=original
            else:module.__dict__.pop('forward',None)
        self.originals.clear()
        self.record['applied']=any(entry['executed_calls']>0 for entry in self.record['blocks'].values())
        self.record['restored']=True
