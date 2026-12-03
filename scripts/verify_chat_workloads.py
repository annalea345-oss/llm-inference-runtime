"""Compare CPU batching modes with varied chat and observed staggered arrivals.

Existing local checkpoints only; SDPA, float32 and two Torch threads are fixed.
Owns one temporary loopback server at a time. No inference implementation change.
"""

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import statistics
from time import perf_counter

import httpx

from llm_runtime.http_benchmark import sample, sse_frames, summarize
from llm_runtime.local_executor import LocalModelExecutor
from scripts.compare_engines import digest, rss_bytes, write_json
from scripts.verify_tensor_batching import BASE, ROOT, MODELS, server, health, clean

VARIANTS = {'single': (False, False), 'batch': (True, False), 'rowwise': (True, True)}


def case(name, prompt, cap):
    return {'id': name, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': cap}


def history_case(name, project, item):
    messages = [{'role': 'system', 'content': 'Use the conversation notes. Answer clearly and briefly.'}]
    for day in range(1, 9):
        messages.extend([
            {'role': 'user', 'content': f'Day {day} notes for {project}: we reviewed the schedule, checked the equipment, and discussed the next delivery. The priority item is {item}. Please remember these notes.'},
            {'role': 'assistant', 'content': f'Noted for day {day}: {project} has reviewed its schedule and equipment. The priority item remains {item}; the team will check the next delivery.'},
        ])
    messages.append({'role': 'user', 'content': 'What is our priority item, and what should we check next? Give two brief sentences.'})
    return {'id': name, 'messages': messages, 'max_tokens': 48}


def workloads():
    return [
        {'id': 'brief', 'arrival': 'together', 'cases': [
            case('capital', 'What is the capital of France? Reply with only the city name.', 16),
            case('arithmetic', 'What is 7 plus 5? Reply with only the number.', 16)]},
        {'id': 'mixed', 'arrival': 'together', 'cases': [
            case('code', 'Write a short Python function that returns the largest number in a list. Include an empty-list check.', 64),
            case('explanation', 'Explain the difference between RAM and disk storage to a beginner. Give one everyday analogy.', 64)]},
        {'id': 'history', 'arrival': 'together', 'cases': [
            history_case('history_a', 'Harbor', 'a replacement water pump'),
            history_case('history_b', 'Orchard', 'a new temperature sensor')]},
        {'id': 'staggered', 'arrival': 'after_first_content', 'cases': [
            case('long_first', 'Explain how a browser loads a webpage, from entering its address to seeing the page. Describe eight steps with a short explanation for each.', 96),
            case('short_late', 'Explain DNS in two short sentences for a beginner.', 32)]},
    ]


class CapturedResponse:
    """Relay complete SSE frames to the existing strict benchmark parser."""

    def __init__(self, response, first_content):
        self.response = response
        self.first_content = first_content
        self.pieces = []

    def __getattr__(self, name):
        return getattr(self.response, name)

    async def aiter_lines(self):
        async for event, data in sse_frames(self.response.aiter_lines()):
            if data != '[DONE]':
                frame = json.loads(data)
                for choice in frame.get('choices', []):
                    content = choice.get('delta', {}).get('content')
                    if isinstance(content, str) and content:
                        self.pieces.append(content)
                        self.first_content.set()
            yield f'event: {event}'
            for line in data.split('\n'):
                yield f'data: {line}'
            yield ''


class CaseClient:
    def __init__(self, client, item, first_content):
        self.client, self.item, self.first_content = client, item, first_content
        self.captured = None

    @asynccontextmanager
    async def stream(self, method, url, *, json, **kwargs):
        payload = {**json, 'messages': self.item['messages']}
        async with self.client.stream(method, url, json=payload, **kwargs) as response:
            self.captured = CapturedResponse(response, self.first_content)
            yield self.captured


async def chat_sample(client, item, *, index=0, first_content=None, timeout=180):
    ready = first_content if first_content is not None else asyncio.Event()
    adapter = CaseClient(client, item, ready)
    row = await sample(adapter, BASE, 'local-model', index=index, prompt='replaced by messages',
                       max_tokens=item['max_tokens'], timeout=timeout)
    row['case'] = item['id']
    row['text'] = ''.join(adapter.captured.pieces) if adapter.captured is not None else ''
    return row


def match_reference(row, expected):
    return {'text': row['text'] == expected['text'], 'usage': row['usage'] == expected['usage'],
            'finish_reason': row['finish_reason'] == expected['finish_reason']}


async def pair_workload(client, workload, *, state_reader=health, timeout=180):
    """Time two completions, proving the first was active before a late submit.

    Health sampling is part of this protocol, identical across modes. Values are
    observations of settled-step counters, not physical peaks. RSS is sampled
    only outside the timed pair by the caller.
    """
    observations, tasks = [], []
    first_content = asyncio.Event()
    arrival = None
    before = await state_reader(client)
    started = perf_counter()

    async def observe():
        while True:
            state = await state_reader(client)
            observations.append({'elapsed_ms': (perf_counter() - started) * 1000,
                'active': state['active_requests'], 'queued': state['queued_requests'],
                'reserved_tokens': state['kv_cache']['reserved_tokens'],
                'used_tokens': state['kv_cache']['used_tokens'],
                'kv_tensor_bytes': state['executor']['kv_tensor_bytes_after_last_step']})
            await asyncio.sleep(0.1)

    observer = asyncio.create_task(observe())
    try:
        tasks.append(asyncio.create_task(chat_sample(client, workload['cases'][0],
            index=0, first_content=first_content, timeout=timeout)))
        if workload['arrival'] == 'after_first_content':
            gate = asyncio.create_task(first_content.wait())
            try:
                await asyncio.wait_for(asyncio.wait([gate, tasks[0]], return_when=asyncio.FIRST_COMPLETED), timeout)
                if not first_content.is_set() or tasks[0].done():
                    raise RuntimeError('first request ended before a staggered arrival could be observed')
                state = await state_reader(client)
                if tasks[0].done() or state['active_requests'] != 1:
                    raise RuntimeError('first request was not active before the late submission')
                arrival = {'first_content_observed': True, 'first_completed_before_submit': False,
                    'active_before_submit': state['active_requests'],
                    'second_submit_offset_ms': (perf_counter() - started) * 1000}
            finally:
                gate.cancel()
                await asyncio.gather(gate, return_exceptions=True)
        elif workload['arrival'] != 'together':
            raise ValueError('unknown arrival policy')
        tasks.append(asyncio.create_task(chat_sample(client, workload['cases'][1], index=1, timeout=timeout)))
        rows = await asyncio.gather(*tasks)
        elapsed = perf_counter() - started
        report = summarize(rows, elapsed)
        report.update(workload=workload['id'], arrival=arrival, observations=observations,
                      executor_before=before['executor'], executor_after=(await state_reader(client))['executor'])
        return report
    finally:
        observer.cancel()
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(observer, *tasks, return_exceptions=True)
        # Do not silently discard a broken observation loop (except cancellation).
        if isinstance(results[0], Exception):
            raise results[0]


async def references(path, cases):
    executor = await LocalModelExecutor.load(str(path), attention_implementation='sdpa')
    try:
        def generate():
            rows = {}
            with executor.torch.inference_mode():
                for item in cases:
                    ids = executor.tokenize_messages(item['messages'])
                    tokens = executor.model.generate(executor.torch.tensor([ids]),
                        attention_mask=executor.torch.ones(1, len(ids), dtype=executor.torch.long),
                        max_new_tokens=item['max_tokens'], do_sample=False, repetition_penalty=1.0,
                        use_cache=True, pad_token_id=executor.tokenizer.eos_token_id)[0, len(ids):].tolist()
                    rows[item['id']] = {'prompt_token_ids': list(ids), 'token_ids': tokens,
                        'text': executor.tokenizer.decode(tokens, skip_special_tokens=True,
                            clean_up_tokenization_spaces=False),
                        'usage': {'prompt_tokens': len(ids), 'completion_tokens': len(tokens),
                                  'total_tokens': len(ids) + len(tokens)},
                        'finish_reason': 'stop' if tokens[-1] in executor.eos_ids else 'length'}
            return rows
        return {'model': json.loads((path / 'runtime_model.json').read_text()),
                'model_files_sha256': {p.name: digest(p) for p in path.iterdir() if p.is_file()},
                'executor': executor.info, 'cases': await executor.worker.run(generate)}
    finally:
        await executor.aclose()


def median_or_none(values):
    values = list(values)
    return statistics.median(values) if values else None


def summarize_runs(reports):
    summary = []
    for model in sorted({r['model'] for r in reports}):
        for workload in sorted({r['workload'] for r in reports}):
            for variant in VARIANTS:
                rows = [r for r in reports if (r['model'],r['workload'],r['variant']) == (model,workload,variant)]
                if not rows:
                    continue
                samples = [s for r in rows for s in r['samples']]
                summary.append({'model': model, 'workload': workload, 'variant': variant, 'runs': len(rows),
                    'all_references_match': all(all(s['reference_match'].values()) for s in samples),
                    'median_tokens_per_second': statistics.median(r['completed_tokens_per_second'] for r in rows),
                    'median_pair_seconds': statistics.median(r['elapsed_seconds'] for r in rows),
                    'median_observed_kv_bytes': statistics.median(max(o['kv_tensor_bytes'] for o in r['observations']) for r in rows),
                    'case_latency_medians_ms': {case: {metric: median_or_none(
                        s['timings_ms'][metric] for s in samples if s['case'] == case and s['timings_ms'][metric] is not None)
                        for metric in ('first_content', 'completion')} for case in sorted({s['case'] for s in samples})}})
    return summary


async def main_async(args):
    if args.repetitions < 1:
        raise ValueError('repetitions must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    suite = workloads()
    files = sorted((ROOT/'src/llm_runtime').glob('*.py')) + [Path(__file__).resolve(), ROOT/'scripts/verify_tensor_batching.py']
    manifest = {'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(),
        'platform': platform.platform(), 'python': platform.python_version(),
        'torch': version('torch'), 'transformers': version('transformers'),
        'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in files},
        'workloads': suite, 'protocol': {'attention': 'sdpa', 'threads': 2, 'dtype': 'float32', 'device': 'cpu',
            'repetitions': args.repetitions, 'requests_per_pair': 2,
            'setting_order': 'rotate three variants between repetitions; reverse workload order on alternate repetitions',
            'excluded': 'model loading, independent references, one single-request preflight and one warmup per server, cleanup and RSS reads',
            'included': '100ms health sampling, chat SSE relay/parsing; stagger includes the first-content gate and health check',
            'memory': 'health KV counters sampled during pairs; RSS readiness/post-run only; neither is a physical peak'}}
    write_json(args.output/'manifest.json', manifest)
    reports = []
    for name in args.models:
        ref = await references(MODELS[name], [c for w in suite for c in w['cases']])
        write_json(args.output/f'{name}-reference.json', ref)
        for rep in range(args.repetitions):
            variants = list(VARIANTS)
            variants = variants[rep%3:] + variants[:rep%3]
            for variant in variants:
                batched, rowwise = VARIANTS[variant]
                label = f'{name}-r{rep+1}-{variant}'
                async with server(MODELS[name], batched, args.output/f'{label}.log',
                                  attention_implementation='sdpa', rowwise_decode=rowwise) as process:
                    async with httpx.AsyncClient(timeout=180, trust_env=False,
                        limits=httpx.Limits(max_connections=8,max_keepalive_connections=8)) as client:
                        ready_rss = await rss_bytes(process.pid)
                        excluded = []
                        for _ in range(2):
                            row = await chat_sample(client, suite[1]['cases'][1])
                            assert row['status'] == 'completed', row
                            row['reference_match'] = match_reference(row, ref['cases'][row['case']])
                            excluded.append(row)
                        write_json(args.output/f'{label}-excluded.json', excluded)
                        await clean(client)
                        for workload in (suite if rep%2==0 else suite[::-1]):
                            report = await pair_workload(client, workload)
                            for row in report['samples']:
                                row['reference_match'] = match_reference(row, ref['cases'][row['case']])
                            report.update(model=name, variant=variant, repetition=rep+1,
                                final=await clean(client), readiness_rss_bytes=ready_rss,
                                post_run_rss_bytes=await rss_bytes(process.pid), host_load=os.getloadavg())
                            write_json(args.output/f'{label}-{workload["id"]}.json', report)
                            assert report['completed'] == report['usage_verified_requests'] == 2, report
                            reports.append(report)
                            print(f'{label} {workload["id"]}: {report["completed_tokens_per_second"]:.2f} tokens/s; '
                                  f'references={all(all(s["reference_match"].values()) for s in report["samples"])}', flush=True)
    manifest.update(status='complete', finished_at=datetime.now(timezone.utc).isoformat(), summary=summarize_runs(reports),
        measured_runs=len(reports), measured_requests=sum(r['completed'] for r in reports),
        measured_output_tokens=sum(s['usage']['completion_tokens'] for r in reports for s in r['samples']),
        reference_mismatches=[{'model':r['model'],'variant':r['variant'],'workload':r['workload'],
            'repetition':r['repetition'],'case':s['case'],'matches':s['reference_match']}
            for r in reports for s in r['samples'] if not all(s['reference_match'].values())])
    write_json(args.output/'manifest.json', manifest)
    print(json.dumps(manifest['summary'],indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == '__main__':
    main()
