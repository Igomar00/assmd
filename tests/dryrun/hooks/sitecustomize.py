"""Test hooks for dry runs of the sampler, loaded by Python at start-up when this folder is on PYTHONPATH.

They change library behaviour from OUTSIDE the sampler, so the same hooks apply to the old and the new code:
  ASSMD_TEST_EXECUTOR=debug|local   every submitit.AutoExecutor uses that cluster instead of SLURM
                                    ('debug' runs each job in this process when its result is asked for).
  ASSMD_TEST_KMEANS_SEED=<int>      deeptime's MiniBatchKMeans gets fixed kmeans++ seed and numpy global shuffle seed,
                                    so clustering is reproducible (old code never seeds it).
Nothing happens when the variables are unset.
"""
import os

if os.environ.get("ASSMD_TEST_EXECUTOR"):
    import submitit

    _auto_init = submitit.AutoExecutor.__init__

    def _test_init(self, folder, cluster=None, **kwargs):
        _auto_init(self, folder, cluster=os.environ["ASSMD_TEST_EXECUTOR"], **kwargs)

    submitit.AutoExecutor.__init__ = _test_init

if os.environ.get("ASSMD_TEST_KMEANS_SEED"):
    import numpy as np
    import deeptime.clustering as dc

    _seed = int(os.environ["ASSMD_TEST_KMEANS_SEED"])

    class _SeededMiniBatchKMeans(dc.MiniBatchKMeans):
        def fit(self, data, *args, **kwargs):
            self.fixed_seed = _seed
            np.random.seed(_seed)
            return super().fit(data, *args, **kwargs)

    dc.MiniBatchKMeans = _SeededMiniBatchKMeans
