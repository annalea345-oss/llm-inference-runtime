"""The diagnostic must preserve execution and remove its scoped hooks."""

import copy
import threading

import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers')

from llm_runtime.local_executor import LocalModelExecutor
from llm_runtime.worker import SerialWorker
from scripts.profile_history_costs import CostProbe, breakdown, run_pair, contexts
from test_local_executor import components


def fixture_cases():
    return [{'id':'a','messages':[{'role':'user','content':'a'}],'max_tokens':4},
            {'id':'b','messages':[{'role':'user','content':'b'}],'max_tokens':4}]


@pytest.mark.parametrize('architecture',['llama','qwen2'])
@pytest.mark.parametrize('variant',['single','batch','rowwise'])
async def test_probe_matches_uninstrumented_and_independent_ids_with_exact_restoration(architecture,variant):
    model,tokenizer,torch = components(architecture=architecture)
    model.set_attn_implementation('sdpa')
    reference=copy.deepcopy(model)
    encodings={'a':(1,4,5),'b':(1,3,7,8,4)}
    tokenizer.apply_chat_template=lambda messages,**kw:encodings[messages[-1]['content']]
    with torch.inference_mode():
        expected=[reference.generate(torch.tensor([ids]),attention_mask=torch.ones(1,len(ids),dtype=torch.long),
            max_new_tokens=4,do_sample=False,repetition_penalty=1.0)[0,len(ids):].tolist() for ids in encodings.values()]
    ex=LocalModelExecutor(model,tokenizer,torch,SerialWorker(),tensor_batching=variant!='single',rowwise_decode=variant=='rowwise')
    cat,pad=torch.cat,torch.nn.functional.pad
    try:
        control=await ex.worker.run(run_pair,ex,fixture_cases(),False)
        probe=await ex.worker.run(run_pair,ex,fixture_cases(),True)
        assert probe['generated_token_ids']==control['generated_token_ids']==expected
        assert probe['final_cache_bytes']==probe['final_active_sequences']==0
        assert torch.cat is cat and torch.nn.functional.pad is pad
        assert 'forward' not in model.__dict__ and '_forward_batch' not in ex.__dict__
        metrics=breakdown(probe)
        assert metrics['remaining_execute_ms']>=0
        for phase in metrics['phases'].values():
            assert phase['outer_tensor_ms']<=phase['pack_ms']+phase['unpack_ms']+1e-6
        if variant=='single':
            assert sum(p['outer_tensor_output_bytes'] for p in metrics['phases'].values())==0
        else:
            assert metrics['phases']['decode']['zero_pad_calls']>0
            assert metrics['phases']['decode']['outer_tensor_output_bytes']>0
    finally:
        await ex.aclose()


async def test_hooks_restore_preexisting_overrides_after_model_failure():
    model,tokenizer,torch=components()
    ex=LocalModelExecutor(model,tokenizer,torch,SerialWorker(),tensor_batching=True)
    cat,pad=torch.cat,torch.nn.functional.pad
    def fail(**kwargs): raise RuntimeError('injected failure')
    model.forward=fail
    original_batch=ex._forward_batch
    ex._forward_batch=original_batch
    try:
        with pytest.raises(RuntimeError,match='diagnostic execution failed'):
            await ex.worker.run(run_pair,ex,fixture_cases(),True)
        assert model.forward is fail and ex._forward_batch is original_batch
        assert torch.cat is cat and torch.nn.functional.pad is pad
        assert ex.active_sequences==ex.cache_bytes==0
    finally:
        await ex.aclose()


async def test_global_hooks_do_not_collect_other_threads_or_model_internal_operations():
    model,tokenizer,torch=components()
    ex=LocalModelExecutor(model,tokenizer,torch,SerialWorker(),tensor_batching=True)
    def check():
        probe=CostProbe(ex)
        tensor=torch.ones(1,2)
        with probe.installed():
            # Simulate the outer pack region for a direct operation check.
            probe.stack.append({'phase':'decode','stage':'pack'})
            torch.cat([tensor,tensor])
            torch.nn.functional.pad(tensor,(0,0))
            def other(): torch.cat([tensor,tensor])
            thread=threading.Thread(target=other)
            thread.start();thread.join()
            probe.stack[-1]['stage']='model'
            torch.cat([tensor,tensor])
            probe.stack.pop()
        ops=probe.metrics()['outer_tensor_operations']
        assert sum(o['calls'] for o in ops)==2
        assert sum(o['zero_pad_calls'] for o in ops)==1
        assert sum(o['output_bytes'] for o in ops)==24
    try:
        await ex.worker.run(check)
    finally:
        await ex.aclose()


def test_contexts_preserve_prior_prompts_but_bound_decode_equally():
    catalog=contexts()
    assert set(catalog)=={'short','history'}
    assert all(c['max_tokens']==16 for pair in catalog.values() for c in pair)
    assert all(len(c['messages'])==18 for c in catalog['history'])
