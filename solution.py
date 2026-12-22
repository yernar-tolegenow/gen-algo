"""Implement all systems. Imports/loaders must not train or generate.

Use assets.asset_path(models_dir, 'tinystories'/'qwen'/'chosen') for prepared
offline files. All four systems and your improved variant execute on the worker.
"""
def load_gru(artifacts_dir):
    raise NotImplementedError('Load your trained CPU GRU')

def load_system(system_id, variant, artifacts_dir, models_dir):
    raise NotImplementedError('Return an object with generate(prefix, seed, limits)')
