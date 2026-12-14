"""Load an audited camera schedule; leave rendering/optimization unchanged."""
import hashlib
import json
from pathlib import Path


def batch_digest(batches):
    return hashlib.sha256(json.dumps(batches, separators=(",", ":")).encode()).hexdigest()


class FixedViewBatchSampler:
    def __init__(self, path, cameras_info, total_views, batch_size):
        plan = json.loads(Path(path).read_text())
        if plan["total_views"] != total_views or plan["batch_size"] != batch_size:
            raise ValueError("Sampling plan and native training budget differ")
        if plan["batches_sha256"] != batch_digest(plan["batches"]):
            raise ValueError("Sampling plan content hash mismatch")
        names = [Path(camera.image_path).name for camera in cameras_info]
        if len(names) != len(set(names)) or set(names) != set(plan["training_pool"]):
            raise ValueError("Native training cameras differ from the audited sampling pool")
        index = {name: i for i, name in enumerate(names)}
        base, update = set(plan["base_pool"]), set(plan["update_pool"])
        if base & update or base | update != set(names):
            raise ValueError("BASE/UPDATE pools do not partition the training cameras")
        self.batches = []
        counts = {"base": 0, "update": 0}
        for batch in plan["batches"]:
            if len(batch) != batch_size or len(set(batch)) != batch_size:
                raise ValueError("Every training batch must contain distinct cameras")
            self.batches.append([index[name] for name in batch])
            counts["base"] += sum(name in base for name in batch)
            counts["update"] += sum(name in update for name in batch)
        if (sum(counts.values()) != total_views or counts != plan["counts"]
                or len(self.batches) != total_views // batch_size):
            raise ValueError("Sampling plan has incorrect actual exposure counts")
        self.base_count, self.update_count = counts["base"], counts["update"]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)
