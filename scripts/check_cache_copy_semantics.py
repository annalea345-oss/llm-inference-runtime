"""Tiny storage-identity check for the installed CPU cache conversion path.

Not a timing benchmark. Run separately from model measurements. No model load,
download, or inference modification. Reports observations rather than requiring
future library versions to keep today's allocation behavior.
"""

import argparse
import hashlib
import inspect
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from scripts.compare_engines import write_json


def check():
    import torch
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer
    with torch.inference_mode():
        keys = torch.arange(16,dtype=torch.float32).reshape(1,2,2,4)
        values = keys + 1
        padded = torch.nn.functional.pad(keys,(0,0,0,0))
        original_cat = torch.cat
        calls = []
        def capture(tensors,*args,**kwargs):
            output = original_cat(tensors,*args,**kwargs)
            calls.append({'input_numels':[t.numel() for t in tensors],
                'output_numel':output.numel(),
                'output_bytes':output.numel()*output.element_size(),
                'shares_storage_with_nonempty_input':any(output.untyped_storage().data_ptr()==t.untyped_storage().data_ptr()
                    for t in tensors if t.numel())})
            return output
        with patch.object(torch,'cat',capture):
            cache = DynamicCache.from_legacy_cache(((keys,values),))
        converted_keys,converted_values = cache[0]
        return {'scope':'tiny CPU float32 storage observation; not model timing, memory peaks, or bus traffic',
            'torch':torch.__version__,'transformers':version('transformers'),
            'input_shape':list(keys.shape),
            'zero_width_pad':{'values_equal':torch.equal(keys,padded),
                'distinct_storage':keys.untyped_storage().data_ptr()!=padded.untyped_storage().data_ptr()},
            'legacy_conversion':{'values_equal':torch.equal(keys,converted_keys) and torch.equal(values,converted_values),
                'keys_distinct_storage':keys.untyped_storage().data_ptr()!=converted_keys.untyped_storage().data_ptr(),
                'values_distinct_storage':values.untyped_storage().data_ptr()!=converted_values.untyped_storage().data_ptr(),
                'cat_calls':calls},
            'installed_source_sha256':{'DynamicCache.from_legacy_cache':hashlib.sha256(
                inspect.getsource(DynamicCache.from_legacy_cache).encode()).hexdigest(),
                'DynamicLayer.update':hashlib.sha256(inspect.getsource(DynamicLayer.update).encode()).hexdigest()},
            'primary_source':'https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists(): raise ValueError('output must be a new file')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,check())
    print(f'Wrote storage observations to {args.output}')


if __name__=='__main__': main()
