"""Concept plans over fixed sources and owned, recorded online image pools."""
from core.training.concept_batch_order import ConceptOrderConfig,build_concept_batch_plan
from core.training.sample_occurrence import source_identity,caption_context,stable_seed

FORMAT='moss-online-concept-v1'


def contract(config):
    concept=ConceptOrderConfig.parse(config.get('concept_batch_order'))
    if concept is None:return None
    return dict(format=FORMAT,config_hash=concept.fingerprint(),identity='canonical-source',collection='base-concept-batch-intervals',ordering='combined-pool')


def rows(plan):
    result=[]
    for batch,label,replay in zip(plan.batches,plan.labels,plan.replay):
        members=[]
        for item,dataset in batch:
            owned=item.get('_moss_online',False)
            value=dict(kind='online' if owned else 'base',source=[str(dataset.unique_id),str(source_identity(item))],
                caption=item.get('caption'),occurrence=item.get('_sample_occurrence'),label=label,replay=replay)
            if owned:value['sha256']=item['_moss_online_identity'].rsplit('/',1)[-1]
            members.append(value)
        result.append(members)
    return result


def validate_state(value,ref=None):
    proof=value.get('concept')
    if not isinstance(proof,dict) or proof.get('format')!=FORMAT or not isinstance(proof.get('state'),dict):
        raise ValueError('MOSS online concept journal proof is missing or incompatible')
    state=proof['state']
    expected=value.get('policy',{}).get('concept',{})
    if expected.get('format')!=FORMAT or state.get('config_hash')!=expected.get('config_hash'):
        raise ValueError('MOSS online concept configuration proof differs')
    if type(state.get('seed')) is not int or type(state.get('batch_count')) is not int:
        raise ValueError('MOSS online concept seed/count proof is invalid')
    if state.get('batch_count')!=len(value['batches']):raise ValueError('MOSS online concept batch proof differs')
    if ref is not None and ref.get('concept')!=proof:raise ValueError('MOSS online concept runtime proof differs')
    return state


def resume_batch_count(trainer, state):
    from .online_crop import validate_training_state
    validate_training_state(trainer, state)
    ref = trainer._moss_online_resume_ref
    count = ref.get('total_batches')
    proof = (ref.get('concept') or {}).get('state') or {}
    if (type(count) is not int or count < 1 or proof.get('batch_count') != count
            or state.get('batches_per_epoch') != count or state.get('epoch') != ref.get('epoch')):
        raise ValueError('MOSS online concept execution batch count differs from its checkpoint journal')
    return count


def prepare(trainer,items,base_plan,datasets,epoch,batch_size,config):
    from . import online_crop as online
    active=online.policy(trainer.config);seed=trainer._concept_order_seed
    planner=trainer.crop_planner or trainer._moss_concept_resolution
    regular=trainer.crop_planner is None
    base_sha=online.digest(online.encoded(online._base_records(base_plan.batches)))
    ref,value=online.recorded_epoch(trainer,epoch)
    if value is not None:
        if value.get('policy')!=active or value.get('base_sha256')!=base_sha:
            raise ValueError('MOSS online concept source plan or policy changed')
        validate_state(value)
        sources=value.get('concept_sources')
        if not isinstance(sources,list):raise ValueError('MOSS online concept source pool is missing')
    else:
        trainer._danbooru_collector.reset_download_cycle();sources=[];seen=set()
        for index in range(len(base_plan.batches)):
            trainer._check_stop_requested()
            if (index+1)%trainer._danbooru_inj_interval:continue
            for ready in trainer._danbooru_collector.drain_batch(trainer._danbooru_inj_batch_size) or []:
                trainer._check_stop_requested()
                with caption_context(stable_seed(FORMAT,seed,epoch,ready.post_id)):
                    if regular:
                        from .online_resolution import record
                        row=record(trainer,ready,epoch,datasets[0])
                    else:row=online._record(trainer,ready,epoch)
                geometry=tuple(row['geometry']) if regular else (row['crop']['bucket_w'],row['crop']['bucket_h'])
                if row['identity'] in seen or geometry in trainer._unfittable_buckets:continue
                seen.add(row['identity']);sources.append(row)
    pool=list(items)
    for row in sources:
        if regular:
            from .online_resolution import item as regular_item
            item=regular_item(trainer,row,epoch,datasets[0])
        else:item=online._item(trainer,row,epoch)
        item.update(_sample_identity=row['identity'],tag_data=row['tag_data'],is_tags_format=True,
            raw_caption=row['caption'],_caption_processing_config=dict(trainer._danbooru_caption_config or {}))
        pool.append((item,datasets[0]))
    plan=build_concept_batch_plan(pool,batch_size,config,epoch,seed)
    from core.training.concept_priority import prioritize_plan
    saved_priority=value['concept']['state'].get('exposure_priority') if value is not None else None
    plan=prioritize_plan(plan,getattr(trainer,'_concept_exposure',None),config,epoch,saved=saved_priority)
    state=plan.state(config,seed,trainer._crop_plan_fingerprint);schedule=rows(plan)
    proof=dict(format=FORMAT,state=state)
    if value is not None:
        if value['concept']!=proof or value['batches']!=schedule:
            raise ValueError('MOSS recorded online concept ordering/exposures/captions changed')
    else:
        previous=getattr(trainer,'_moss_online_ref',None) or getattr(trainer,'_moss_online_resume_ref',None) or {}
        prior=previous.get('prefix_injected_batches',0) if previous.get('epoch',-1)<epoch else 0
        value=dict(format=online.FORMAT,epoch=epoch,policy=active,base_sha256=base_sha,
            base_batches=len(base_plan.batches),prior_injected_batches=prior,injected_batches=len(schedule)-len(base_plan.batches),
            concept=proof,concept_sources=sources,batches=schedule)
        state_hook=getattr(planner,'online_state',None)
        if callable(state_hook):value['curriculum']=state_hook(epoch,len(base_plan.batches))
        payload=online.encoded(value);sha=online.digest(payload);name=f'epoch-{epoch:06d}-{sha}.json'
        online.atomic(online.root(trainer)/name,payload);ref=dict(file=name,sha256=sha,epoch=epoch)
    trainer._moss_online_ref=dict(ref,base_batches=value['base_batches'],total_batches=len(schedule),
        injected_batches=value['injected_batches'],prefix_injected_batches=value['prior_injected_batches']+value['injected_batches'],concept=proof)
    finish=getattr(planner,'finish_online_epoch',None)
    if callable(finish):finish(trainer,value);trainer._moss_online_ref['curriculum']=value['curriculum']
    else:
        trainer.crop_planner._batches_per_epoch[epoch]=len(base_plan.batches)
        trainer._crop_step_offsets=trainer.crop_planner.step_offsets(trainer._grad_mnt_online)
    online.prune(trainer,epoch)
    return plan
