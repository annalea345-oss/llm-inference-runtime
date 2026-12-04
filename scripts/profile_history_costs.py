"""Offline CPU history-cost breakdown; no serving/runtime implementation change.

Runs the real round-robin budget-32 planner on two fixed arrivals. Separates
model calls from pre-model packing and post-model unpacking, and times explicit
outer pad/cat calls. Paired uninstrumented controls quantify probe overhead.
"""

import argparse
import asyncio
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import statistics
import threading
from time import perf_counter
from unittest.mock import patch

from llm_runtime.batching import ContinuousBatchScheduler
from llm_runtime.config import RuntimeConfig
from llm_runtime.local_executor import LocalModelExecutor
from llm_runtime.protocol import InferenceRequest
from scripts.compare_engines import ROOT, digest, write_json
from scripts.verify_chat_workloads import references, workloads
from scripts.verify_tensor_batching import MODELS

VARIANTS = {'single': (False, False), 'batch': (True, False), 'rowwise': (True, True)}


def contexts():
    suite = {w['id']: w for w in workloads()}
    return {name: [{**c, 'max_tokens': 16} for c in suite[key]['cases']]
            for name, key in [('short','mixed'), ('history','history')]}


class CostProbe:
    """Scoped hooks for one offline model worker; never install on a server.

    Python cat/pad hooks are process-wide while active, but only collect on the
    owning thread outside model.forward. Model-internal cache updates remain in
    model time. Timing metadata is computed after the wrapped operation returns.
    """

    def __init__(self, executor):
        self.executor = executor
        self.owner = threading.get_ident()
        self.stack = []
        self.phases = {}
        self.current_phase = None
        self.reset_step()

    def reset_step(self):
        self.forwards = []
        self.operations = defaultdict(lambda: {'calls':0, 'ms':0.0, 'output_bytes':0, 'zero_pad_calls':0})

    def operation(self, original, kind):
        def call(*args, **kwargs):
            frame = self.stack[-1] if self.stack and threading.get_ident() == self.owner else None
            if frame is None or frame['stage'] == 'model':
                return original(*args, **kwargs)
            started = perf_counter()
            output = original(*args, **kwargs)
            elapsed = (perf_counter() - started) * 1000
            metric = self.operations[(frame['phase'], frame['stage'], kind)]
            metric['calls'] += 1
            metric['ms'] += elapsed
            metric['output_bytes'] += output.numel() * output.element_size()
            if kind == 'pad':
                padding = args[1] if len(args)>1 else kwargs['pad']
                metric['zero_pad_calls'] += not any(padding)
            return output
        return call

    @contextmanager
    def installed(self):
        ex = self.executor
        model = ex.model
        original_model = model.forward
        original_batch = ex._forward_batch
        model_had_override = 'forward' in model.__dict__
        batch_had_override = '_forward_batch' in ex.__dict__
        model_override = model.__dict__.get('forward')
        batch_override = ex.__dict__.get('_forward_batch')

        def forward_batch(chunks, states):
            # The real executor groups by request phase before calling this.
            phases = {self.phases[rid] for rid,state in ex._states.items()
                      if any(state is s for s in states)}
            if len(phases) != 1:
                raise RuntimeError('probe expected one phase per forward group')
            frame = {'phase':phases.pop(), 'stage':'pack', 'started':perf_counter(),
                     'calls':0, 'pack_ms':0.0, 'model_ms':0.0, 'unpack_ms':0.0}
            self.stack.append(frame)
            try:
                return original_batch(chunks,states)
            finally:
                ended = perf_counter()
                if frame['calls']:
                    frame['unpack_ms'] = (ended-frame['model_ended'])*1000
                self.stack.pop()
                self.forwards.append({k:v for k,v in frame.items() if k in
                    ('phase','rows','width','calls','pack_ms','model_ms','unpack_ms')})

        def model_forward(**kwargs):
            frame = self.stack[-1] if self.stack else None
            rows,width = tuple(kwargs['input_ids'].shape)
            started = perf_counter()
            if frame is not None:
                frame.update(stage='model', rows=rows, width=width, calls=frame['calls']+1,
                             pack_ms=(started-frame['started'])*1000)
            try:
                return original_model(**kwargs)
            finally:
                ended = perf_counter()
                if frame is not None:
                    frame.update(stage='unpack', model_ms=(ended-started)*1000, model_ended=ended)
                else:
                    self.forwards.append({'phase':self.current_phase, 'rows':rows,'width':width,'calls':1,
                        'pack_ms':0.0,'model_ms':(ended-started)*1000,'unpack_ms':0.0})

        # Restore even when the executor returns an exception object for a group.
        try:
            with ExitStack() as scope:
                scope.enter_context(patch.object(ex.torch, 'cat', self.operation(ex.torch.cat,'cat')))
                scope.enter_context(patch.object(ex.torch.nn.functional, 'pad',
                    self.operation(ex.torch.nn.functional.pad,'pad')))
                model.forward = model_forward
                ex._forward_batch = forward_batch
                yield self
        finally:
            if model_had_override: model.forward = model_override
            else: model.__dict__.pop('forward',None)
            if batch_had_override: ex._forward_batch = batch_override
            else: ex.__dict__.pop('_forward_batch',None)
            self.stack.clear()

    def metrics(self):
        return {'forwards':self.forwards,
                'outer_tensor_operations':[{'phase':phase,'stage':stage,'operation':kind,**v}
                    for (phase,stage,kind),v in self.operations.items()]}


def run_pair(executor, cases, instrumented):
    requests = [InferenceRequest(c['id'],c['max_tokens']) for c in cases]
    for request,c in zip(requests,cases):
        request.prompt_token_ids = executor.tokenize_messages(c['messages'])
        request.phase = 'prefill'
    planner = ContinuousBatchScheduler(executor,RuntimeConfig(max_active_requests=2))
    planner._active.extend(requests)
    ids = {r.request_id:[] for r in requests}
    samples = []
    probe = CostProbe(executor) if instrumented else None
    started = perf_counter()
    try:
        with probe.installed() if probe is not None else nullcontext():
            while planner._active:
                steps = planner._plan()
                if probe is not None:
                    probe.reset_step()
                    probe.phases = {s.request.request_id:s.phase for s in steps}
                before_bytes = executor.cache_bytes
                tick = perf_counter()
                if executor.tensor_batching:
                    results = executor._execute_batch(tuple(steps))
                else:
                    results = []
                    for step in steps:
                        if probe is not None: probe.current_phase = step.phase
                        results.append(executor._execute(step))
                elapsed = (perf_counter()-tick)*1000
                if any(isinstance(r,BaseException) for r in results):
                    raise RuntimeError('diagnostic execution failed')
                # Metadata/planner updates are outside the execute-step wall time.
                row = {'phases':[s.phase for s in steps],
                       'prefill_tokens':sum(s.token_count for s in steps if s.phase=='prefill'),
                       'decode_tokens':sum(s.phase=='decode' for s in steps),
                       'execute_ms':elapsed, 'cache_bytes_before':before_bytes,
                       'cache_bytes_after':executor.cache_bytes}
                if probe is not None: row.update(probe.metrics())
                samples.append(row)
                finished = []
                for step,result in zip(steps,results):
                    r = step.request
                    if step.phase=='prefill':
                        r.prefilled_tokens += step.token_count
                        if r.prefilled_tokens == r.prompt_token_count: r.phase='decode'
                    else:
                        ids[r.request_id].append(result.token_id)
                        r.generated_tokens += 1
                        if result.finish_reason=='eos' or r.generated_tokens==r.max_tokens:
                            r.phase='finished'
                            finished.append(r)
                for r in finished:
                    planner._active.remove(r)
                    executor.release_request(r.request_id)
        token_ids = [ids[r.request_id] for r in requests]
        return {'instrumented':instrumented,'prompt_tokens':[r.prompt_token_count for r in requests],
                'generated_token_ids':token_ids,
                'generated_ids_sha256':hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),
                'pair_wall_ms':(perf_counter()-started)*1000,
                'execute_wall_ms':sum(s['execute_ms'] for s in samples),
                'samples':samples,'final_cache_bytes':executor.cache_bytes,
                'final_active_sequences':executor.active_sequences}
    finally:
        for r in requests: executor.release_request(r.request_id)


def breakdown(report):
    phases = {}
    for phase in ('prefill','decode'):
        forwards = [f for s in report['samples'] for f in s.get('forwards',[]) if f['phase']==phase]
        operations = [o for s in report['samples'] for o in s.get('outer_tensor_operations',[]) if o['phase']==phase]
        phases[phase] = {key:sum(f[key] for f in forwards) for key in ('pack_ms','model_ms','unpack_ms')}
        phases[phase].update(forward_calls=sum(f['calls'] for f in forwards),
            batched_calls=sum(f.get('rows',0)>1 for f in forwards),
            outer_tensor_ms=sum(o['ms'] for o in operations),
            outer_tensor_output_bytes=sum(o['output_bytes'] for o in operations),
            zero_pad_calls=sum(o['zero_pad_calls'] for o in operations),
            tensor_operations=[{'stage':stage,'operation':op,
                **{key:sum(o[key] for o in operations if o['stage']==stage and o['operation']==op)
                   for key in ('calls','ms','output_bytes','zero_pad_calls')}}
                for stage in ('pack','unpack') for op in ('pad','cat')])
    covered = sum(sum(p[k] for k in ('pack_ms','model_ms','unpack_ms')) for p in phases.values())
    return {'phases':phases,'remaining_execute_ms':report['execute_wall_ms']-covered}


async def main_async(args):
    if args.repetitions<1: raise ValueError('repetitions must be positive')
    args.output.mkdir(parents=True,exist_ok=False)
    catalog = contexts()
    sources = sorted((ROOT/'src/llm_runtime').glob('*.py')) + [Path(__file__).resolve(),
        ROOT/'scripts/verify_chat_workloads.py',ROOT/'scripts/compare_engines.py']
    manifest = {'status':'running','started_at':datetime.now(timezone.utc).isoformat(),
        'python':platform.python_version(),'platform':platform.platform(),
        'torch':version('torch'),'transformers':version('transformers'),
        'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in sources},
        'contexts':catalog,'protocol':{'attention':'sdpa','threads':2,'dtype':'float32','device':'cpu',
            'policy':'round_robin','token_budget':32,'requests_per_pair':2,'output_cap':16,
            'repetitions':args.repetitions,'scope':'fixed pair worker diagnostic, not HTTP throughput',
            'order':'rotate modes; reverse contexts and instrumented/control order on alternate repetitions',
            'excluded':'loading, direct references, one short-pair warmup per loaded mode',
            'tensor_bytes':'sum of explicit outer pad/cat output sizes, not physical traffic or peak memory'}}
    write_json(args.output/'manifest.json',manifest)
    reports = []
    for model in args.models:
        ref = await references(MODELS[model],[c for cases in catalog.values() for c in cases])
        write_json(args.output/f'{model}-reference.json',ref)
        for rep in range(args.repetitions):
            modes = list(VARIANTS); modes = modes[rep%3:]+modes[:rep%3]
            for mode in modes:
                batched,rowwise = VARIANTS[mode]
                ex = await LocalModelExecutor.load(str(MODELS[model]),tensor_batching=batched,
                    rowwise_decode=rowwise,attention_implementation='sdpa')
                try:
                    await ex.worker.run(run_pair,ex,catalog['short'],False)
                    for context in (list(catalog) if rep%2==0 else list(catalog)[::-1]):
                        for instrumented in ((False,True) if rep%2==0 else (True,False)):
                            row = await ex.worker.run(run_pair,ex,catalog[context],instrumented)
                            expected = [ref['cases'][c['id']]['token_ids'] for c in catalog[context]]
                            row.update(model=model,variant=mode,context=context,repetition=rep+1,
                                matches_reference_ids=row['generated_token_ids']==expected)
                            if instrumented: row['breakdown']=breakdown(row)
                            assert row['final_cache_bytes']==row['final_active_sequences']==0
                            label=f'{model}-r{rep+1}-{mode}-{context}-{"probe" if instrumented else "control"}'
                            write_json(args.output/f'{label}.json',row)
                            reports.append(row)
                            print(f'{label}: {row["execute_wall_ms"]:.1f} ms; reference={row["matches_reference_ids"]}',flush=True)
                finally:
                    await ex.aclose()
    summary = []
    for model in args.models:
        for mode in VARIANTS:
            for context in catalog:
                rows = [r for r in reports if (r['model'],r['variant'],r['context'])==(model,mode,context)]
                probes = [r for r in rows if r['instrumented']]
                controls = [r for r in rows if not r['instrumented']]
                control = statistics.median(r['execute_wall_ms'] for r in controls)
                probe = statistics.median(r['execute_wall_ms'] for r in probes)
                summary.append({'model':model,'variant':mode,'context':context,
                    'all_ids_match':all(r['matches_reference_ids'] for r in rows),
                    'control_execute_ms':control,'probe_execute_ms':probe,'probe_control_ratio':probe/control,
                    'phases':{phase:{k:statistics.median(r['breakdown']['phases'][phase][k] for r in probes)
                        for k in ('pack_ms','model_ms','unpack_ms','forward_calls','batched_calls','outer_tensor_ms',
                                  'outer_tensor_output_bytes','zero_pad_calls')} for phase in ('prefill','decode')},
                    'remaining_execute_ms':statistics.median(r['breakdown']['remaining_execute_ms'] for r in probes)})
    manifest.update(status='complete',finished_at=datetime.now(timezone.utc).isoformat(),summary=summary,
        diagnostic_pairs=len(reports),all_ids_match=all(r['matches_reference_ids'] for r in reports))
    write_json(args.output/'manifest.json',manifest)
    print(json.dumps(summary,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--repetitions',type=int,default=3)
    parser.add_argument('--output',type=Path,required=True)
    asyncio.run(main_async(parser.parse_args()))


if __name__=='__main__': main()
