from collections import defaultdict

import numpy as np
from torch.utils.data import Sampler


class IdentityBatchSampler(Sampler):
    """Sample P different identities and K observations per identity."""

    def __init__(self, subjects, identities, observations, seed, steps=None):
        self.groups = defaultdict(list)
        for index, subject in enumerate(subjects):
            self.groups[subject].append(index)
        if not 2 <= identities <= len(self.groups) or observations < 2:
            raise ValueError("The batch needs at least two identities and two observations per identity.")
        self.identities = identities
        self.observations = observations
        self.seed = seed
        self.epoch = 0
        if steps is not None and steps < 1:
            raise ValueError("The step budget must be positive.")
        inferred = (len(subjects) + identities * observations - 1) // (identities * observations)
        self.batches = inferred if steps is None else steps

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        names = sorted(self.groups)
        for _ in range(self.batches):
            indices = []
            for subject in rng.choice(names, self.identities, replace=False):
                group = self.groups[subject]
                indices.extend(rng.choice(group, self.observations, replace=len(group) < self.observations).tolist())
            yield indices

    def __len__(self):
        return self.batches
