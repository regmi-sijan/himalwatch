"""The eyes that can be swapped: fixed rules, a boosted-tree classifier, and a small U-Net (deep learning).

All three answer the same question for each pixel (other / water / ice), so the supervisor can test them against
each other and keep whichever scores best on places it was never trained on.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .detect import OTHER, Terrain, feature_stack, rule_probabilities


class Rules:
    kind = "rules"

    def __init__(self, numbers: dict):
        self.numbers = dict(numbers)

    def predict(self, chip, ter):
        return rule_probabilities(chip, ter, self.numbers)


class Trees:
    """Gradient-boosted decision trees on 14 features per pixel."""
    kind = "trees"

    def __init__(self, model):
        self.model = model

    @staticmethod
    def train(samples, seed=0, per_class=4000, iterations=140):
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng, X, y = np.random.default_rng(seed), [], []
        quota = max(60, per_class * 3 // max(len(samples), 1))
        for chip, ter, truth in samples:
            f = feature_stack(chip, ter)
            use = chip.clear & (truth < 255)
            for c in range(3):
                spots = np.flatnonzero(use & (truth == c))
                if len(spots):
                    pick = rng.choice(spots, min(quota, len(spots)), replace=False)
                    X.append(f.reshape(-1, f.shape[-1])[pick])
                    y.append(np.full(len(pick), c))
        model = HistGradientBoostingClassifier(max_iter=iterations, learning_rate=.1, max_leaf_nodes=24,
                                               l2_regularization=1.0, random_state=seed)
        return Trees(model.fit(np.concatenate(X), np.concatenate(y)))

    def predict(self, chip, ter):
        f = feature_stack(chip, ter)
        p = self.model.predict_proba(f.reshape(-1, f.shape[-1]))
        full = np.zeros((p.shape[0], 3), "float32")
        full[:, self.model.classes_.astype(int)] = p
        return full.reshape(*f.shape[:2], 3).transpose(2, 0, 1)

    def save(self, path: Path):
        import joblib
        joblib.dump(self.model, path)

    @staticmethod
    def load(path):
        import joblib
        return Trees(joblib.load(path))


def torch_ready() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _net(c_in=10, base=12):
    import torch
    from torch import nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(True),
                             nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.d1, self.d2, self.d3 = block(c_in, base), block(base, base * 2), block(base * 2, base * 4)
            self.u2, self.u1 = block(base * 6, base * 2), block(base * 3, base)
            self.out = nn.Conv2d(base, 3, 1)

        def forward(self, x):
            up = lambda t: nn.functional.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
            a = self.d1(x)
            b = self.d2(nn.functional.max_pool2d(a, 2))
            c = self.d3(nn.functional.max_pool2d(b, 2))
            b = self.u2(torch.cat([b, up(c)], 1))
            return self.out(self.u1(torch.cat([a, up(b)], 1)))
    return UNet()


def _deep_inputs(chip, ter):
    f = feature_stack(chip, ter)
    return np.concatenate([f[..., :8], f[..., 12:14]], -1).transpose(2, 0, 1)


class DeepNet:
    """A compact U-Net: looks at shapes and surroundings, not only single pixels."""
    kind = "unet"

    def __init__(self, net):
        self.net = net.eval()

    @staticmethod
    def train(samples, seed=0, steps=260, size=96, batch=12):
        import torch
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        data = []
        for chip, ter, truth in samples:
            t = np.where(chip.clear, truth, 255).astype("int64")
            pad = [(0, max(0, size - s)) for s in t.shape]
            data.append((np.pad(_deep_inputs(chip, ter), [(0, 0)] + pad), np.pad(t, pad, constant_values=255)))
        net = _net()
        opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 3.0, 1.2]), ignore_index=255)
        for _ in range(steps):
            xs, ys = [], []
            for _ in range(batch):
                x, y = data[rng.integers(len(data))]
                wet = np.argwhere(y == 1)
                if len(wet) and rng.random() < .6:              # look at shorelines more often than at bare rock
                    r, c = wet[rng.integers(len(wet))] - rng.integers(0, size, 2)
                else:
                    r, c = rng.integers(0, np.array(y.shape) - size + 1)
                r, c = np.clip([r, c], 0, np.array(y.shape) - size)
                a, b = x[:, r:r + size, c:c + size], y[r:r + size, c:c + size]
                k = rng.integers(4)
                a, b = np.rot90(a, k, (1, 2)), np.rot90(b, k)
                if rng.random() < .5:
                    a, b = a[:, ::-1], b[::-1]
                xs.append(a.copy())
                ys.append(b.copy())
            net.train()
            loss = loss_fn(net(torch.from_numpy(np.stack(xs))), torch.from_numpy(np.stack(ys)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
        return DeepNet(net)

    def predict(self, chip, ter):
        import torch
        x = _deep_inputs(chip, ter)
        h, w = x.shape[1:]
        pad = [(0, 0), (0, -h % 4), (0, -w % 4)]
        with torch.no_grad():
            p = torch.softmax(self.net(torch.from_numpy(np.pad(x, pad, mode="edge"))[None]), 1)[0]
        return p.numpy()[:, :h, :w]

    def save(self, path):
        import torch
        torch.save(self.net.state_dict(), path)

    @staticmethod
    def load(path):
        import torch
        net = _net()
        net.load_state_dict(torch.load(path, weights_only=True))
        return DeepNet(net)


# -- the current champion --------------------------------------------------------------------------------------
def champion(db, cfg) -> tuple[int, object, dict]:
    """(model id, model, numbers). Creates version 1, the plain rules, on first use."""
    row = db.one("SELECT * FROM models WHERE status='champion' ORDER BY id DESC LIMIT 1")
    if row is None:
        from .db import now
        db.insert("models", kind="rules", spec=dict(cfg["detect"]), status="champion", score={}, created=now())
        row = db.one("SELECT * FROM models WHERE status='champion'")
    return row["id"], open_model(row), json.loads(row["spec"])


def eye(db, cfg, kind: str) -> tuple[int, object, dict]:
    """The model that measures this kind of site. Challengers are only ever tested on lakes, because clean snow outside a
    glacier cannot be marked right or wrong. So glaciers keep the fixed, published band-ratio rules: version 0."""
    if kind == "lake":
        return champion(db, cfg)
    return 0, Rules(cfg["detect"]), dict(cfg["detect"])


def open_model(row):
    if row["kind"] == "rules":
        return Rules(json.loads(row["spec"]))
    return {"trees": Trees, "unet": DeepNet}[row["kind"]].load(row["path"])


def segment(model, chip, ter: Terrain) -> np.ndarray:
    p = model.predict(chip, ter)
    p[:, ~chip.clear] = np.eye(3, dtype="float32")[OTHER][:, None]
    return p
