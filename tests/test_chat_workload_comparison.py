"""Offline tests for the new measurement harness, not model performance tests."""

import asyncio
import json

import httpx
import pytest

from llm_runtime.chat import ChatRequest
from scripts import verify_chat_workloads as study


def test_catalog_is_valid_chat_with_distinct_cases_and_scripted_histories():
    suite = study.workloads()
    assert [w['id'] for w in suite] == ['brief','mixed','history','staggered']
    assert len({c['id'] for w in suite for c in w['cases']}) == 8
    for w in suite:
        assert len(w['cases']) == 2
        for c in w['cases']:
            ChatRequest(model='local-model',messages=c['messages'],max_tokens=c['max_tokens'])
    assert all(len(c['messages']) == 18 for c in suite[2]['cases'])
    assert suite[3]['arrival'] == 'after_first_content'


class ByteStream(httpx.AsyncByteStream):
    def __init__(self, text):
        self.data = text.encode()
    async def __aiter__(self):
        # Split UTF-8 sequences and SSE boundaries, not just complete frames.
        for i in range(0,len(self.data),3):
            yield self.data[i:i+3]


def stream_body(*, content=True, usage=True, done=True):
    def chunk(choices, **kw):
        return {'id':'chatcmpl-test','object':'chat.completion.chunk','created':1,
                'model':'local-model','choices':choices,**kw}
    def choice(delta,reason=None):
        return [{'index':0,'delta':delta,'finish_reason':reason}]
    frames = [chunk(choice({'role':'assistant','content':''}))]
    if content:
        frames += [chunk(choice({'content':'blå'})),chunk(choice({'content':'bær'}))]
    frames.append(chunk(choice({},'stop')))
    if usage:
        frames.append(chunk([],usage={'prompt_tokens':8,'completion_tokens':2,'total_tokens':10}))
    return ''.join('data: '+json.dumps(f,ensure_ascii=False)+'\n\n' for f in frames) + ('data: [DONE]\n\n' if done else '')


async def test_capture_preserves_history_payload_unicode_usage_and_finish():
    item = study.workloads()[2]['cases'][0]
    async def handler(request):
        payload=json.loads(request.content)
        assert payload['messages'] == item['messages']
        assert payload['max_tokens'] == 48 and payload['stream_options']['include_usage']
        return httpx.Response(200, headers={'content-type':'text/event-stream','x-request-id':'test'},
                              stream=ByteStream(stream_body()))
    ready=asyncio.Event()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        row=await study.chat_sample(client,item,first_content=ready)
    assert row['status']=='completed' and row['text']=='blåbær' and ready.is_set()
    assert row['usage']==dict(prompt_tokens=8,completion_tokens=2,total_tokens=10)
    assert row['finish_reason']=='stop' and row['case']==item['id']


@pytest.mark.parametrize('options', [{'usage':False}, {'done':False}])
async def test_capture_retains_strict_parser_failure(options):
    async def handler(request):
        return httpx.Response(200,headers={'content-type':'text/event-stream'},stream=ByteStream(stream_body(**options)))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        row=await study.chat_sample(client,study.workloads()[0]['cases'][0])
    assert row['status']=='error'


async def test_role_chunk_does_not_trigger_first_content_for_empty_reply():
    async def handler(request):
        return httpx.Response(200,headers={'content-type':'text/event-stream'},stream=ByteStream(stream_body(content=False)))
    ready=asyncio.Event()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        row=await study.chat_sample(client,study.workloads()[0]['cases'][0],first_content=ready)
    assert row['status']=='completed' and not ready.is_set()
    assert row['timings_ms']['first_content'] is None and row['text']==''
    assert study.median_or_none([]) is None


def completed(item):
    return {'case':item['id'],'status':'completed','usage':dict(prompt_tokens=4,completion_tokens=2,total_tokens=6),
            'timings_ms':dict(headers=1,first_content=2,completion=3,content_delta_gaps=[]),
            'elapsed_ms':3,'finish_reason':'stop','text':'ok'}


async def state(_client):
    return {'active_requests':1,'queued_requests':0,'kv_cache':dict(reserved_tokens=8,used_tokens=4),
            'executor':{'kv_tensor_bytes_after_last_step':128}}


async def test_staggered_pair_waits_for_content_while_first_is_active(monkeypatch):
    second_started=asyncio.Event()
    submitted=[]
    async def send(client,item,*,index=0,first_content=None,timeout=180):
        submitted.append(index)
        if index==0:
            first_content.set()
            await second_started.wait()
        else:
            second_started.set()
        return completed(item)
    monkeypatch.setattr(study,'chat_sample',send)
    report=await study.pair_workload(None,study.workloads()[3],state_reader=state)
    assert submitted==[0,1] and report['completed']==2
    assert report['arrival']['first_content_observed']
    assert report['arrival']['active_before_submit']==1
    assert not report['arrival']['first_completed_before_submit']


async def test_failed_first_stream_cannot_be_reported_as_staggered_overlap(monkeypatch):
    submitted=[]
    async def send(client,item,**kw):
        submitted.append(kw['index'])
        return completed(item)
    monkeypatch.setattr(study,'chat_sample',send)
    with pytest.raises(RuntimeError,match='ended before'):
        await study.pair_workload(None,study.workloads()[3],state_reader=state)
    assert submitted==[0]


async def test_cancelled_pair_closes_both_clients(monkeypatch):
    second_started=asyncio.Event()
    finished=[]
    async def send(client,item,*,index=0,first_content=None,timeout=180):
        try:
            if index==0: first_content.set()
            else: second_started.set()
            await asyncio.Event().wait()
        finally:
            finished.append(index)
    monkeypatch.setattr(study,'chat_sample',send)
    task=asyncio.create_task(study.pair_workload(None,study.workloads()[3],state_reader=state))
    await asyncio.wait_for(second_started.wait(),1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert sorted(finished)==[0,1]


@pytest.mark.parametrize('field,value', [('text','wrong'), ('usage',dict(prompt_tokens=4,completion_tokens=1,total_tokens=5)), ('finish_reason','length')])
def test_reference_disagreement_is_recorded_by_field(field,value):
    row=completed({'id':'a'})
    expected={k:row[k] for k in ('text','usage','finish_reason')}
    row[field]=value
    result=study.match_reference(row,expected)
    assert not result[field] and sum(result.values())==2


def test_summary_keeps_case_latencies_and_flags_non_equivalent_outputs():
    item={'id':'a'}
    row=completed(item)
    row['reference_match']={'text':False,'usage':True,'finish_reason':True}
    report={'model':'test','workload':'mixed','variant':'single','samples':[row],
            'completed_tokens_per_second':2,'elapsed_seconds':1,
            'observations':[{'kv_tensor_bytes':128}]}
    result=study.summarize_runs([report])[0]
    assert result['runs']==1 and not result['all_references_match']
    assert result['case_latency_medians_ms']['a']==dict(first_content=2,completion=3)
    assert result['median_observed_kv_bytes']==128
