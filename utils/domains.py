from pathlib import Path

import yaml

from models.krtp import DomainKey


class DomainPlan:
    def __init__(self, path):
        with Path(path).open(encoding="utf-8") as stream:
            self.specification = yaml.safe_load(stream)
        if not isinstance(self.specification, dict):
            raise ValueError("A domain plan must be a YAML mapping.")
        seeds = self.specification.get("domains")
        if not isinstance(seeds, dict) or not seeds or any(not isinstance(label, str) or not label for label in seeds):
            raise ValueError("The domain plan requires a mapping of domain labels to 128-bit hexadecimal seeds.")
        self.domains = {label: DomainKey.from_hex(label, value) for label, value in seeds.items()}
        if len({key.fingerprint for key in self.domains.values()}) != len(self.domains):
            raise ValueError("Each domain label must identify a distinct key.")

    def key(self, label):
        if not isinstance(label, str) or label not in self.domains:
            raise ValueError("The requested domain label is absent from the domain plan.")
        return self.domains[label]

    def enrollment(self):
        return self.key(self.specification.get("enrollment"))

    def training(self, minimum):
        keys = self._keys(self.specification.get("training"), minimum)
        if self.enrollment() in keys:
            raise ValueError("The enrollment domain must be distinct from the training domains.")
        return keys

    def has_linkage(self):
        return isinstance(self.specification.get("linkage"), dict)

    def linkage(self, *, strict_counts=False):
        linkage = self.specification.get("linkage")
        if not isinstance(linkage, dict):
            raise ValueError("Linkage requires a recorded domain schedule.")
        fit_pairs = self._pair_list(linkage.get("fit"))
        val_pairs = self._pair_list(linkage.get("val"))
        test_pair = self._pair(linkage.get("test"))
        retired_pair = self._pair(linkage["retired"]) if "retired" in linkage else None
        fresh_labels = linkage.get("fresh")
        if not isinstance(fresh_labels, list) or not fresh_labels:
            raise ValueError("The linkage schedule requires fresh domain pairs.")
        fresh_pairs = [self._pair(pair) for pair in fresh_labels]
        if strict_counts and (
            len(fit_pairs) != 4 or len(val_pairs) != 2 or len(fresh_pairs) != 20 or retired_pair is None
        ):
            raise ValueError(
                "Strict Table S1C/S4 linkage protocol requires 4 fitting pairs, 2 validation pairs, "
                "20 fresh test pairs, and an explicit linkage.retired pair for K2."
            )
        fit_keys = {key for pair in fit_pairs for key in pair}
        val_keys = {key for pair in val_pairs for key in pair}
        if fit_keys.intersection(val_keys):
            raise ValueError("Linkage fitting and validation key pairs must use disjoint domains.")
        development = fit_keys | val_keys
        fresh = [key for pair in fresh_pairs for key in pair]
        evaluation = list(test_pair) + fresh + (list(retired_pair) if retired_pair is not None else [])
        if development.intersection(evaluation) or len(set(fresh)) != len(fresh):
            raise ValueError("Fresh and fixed evaluation domains must be independent of linkage fitting and validation.")
        cycles = self._keys(linkage["reissuance"], 2) if "reissuance" in linkage else []
        keys = {"fit": fit_pairs, "val": val_pairs, "test": test_pair, "retired": retired_pair}
        return keys, fresh_pairs, cycles

    def _keys(self, labels, minimum):
        if not isinstance(labels, list) or len(labels) < minimum:
            raise ValueError(f"The schedule requires at least {minimum} recorded domain labels.")
        keys = [self.key(label) for label in labels]
        if len(set(keys)) != len(keys):
            raise ValueError("The domain labels in a schedule must be distinct.")
        return keys

    def _pair(self, labels):
        if not isinstance(labels, list) or len(labels) != 2:
            raise ValueError("Each linkage domain pair must contain exactly two labels.")
        return self._keys(labels, 2)

    def _pair_list(self, entry):
        if not isinstance(entry, list) or not entry:
            raise ValueError("Provide a domain pair or a nonempty list of domain pairs.")
        if len(entry) == 2 and all(isinstance(item, str) for item in entry):
            return [self._pair(entry)]
        pairs = [self._pair(item) for item in entry]
        seen = {frozenset(pair) for pair in pairs}
        if len(seen) != len(pairs):
            raise ValueError("Duplicate domain pairs are not permitted in a linkage split.")
        return pairs


def domain_plan(path, required):
    if path is not None:
        return DomainPlan(path)
    if required:
        raise ValueError("Use --domains with the recorded protection-domain plan.")
    return None
