#!/usr/bin/env python3
"""
GeoTemp-ZTFL evaluation suite on the GPU (results + tables + figures).

Run from this folder with the CUDA environment:
    /opt/ai-ml/bin/python3 "geotemp_ztfl_evaluation_final_v6.py" --mode smoke    # quick code check
    /opt/ai-ml/bin/python3 "geotemp_ztfl_evaluation_final_v6.py" --mode screen   # Table 5, choose --cct-sign
    /opt/ai-ml/bin/python3 "geotemp_ztfl_evaluation_final_v6.py" --mode tune --resume          # detector, dev seeds only
    /opt/ai-ml/bin/python3 "geotemp_ztfl_evaluation_final_v6.py" --mode all --resume --tuned   # every table and figure
    add --resume to continue an interrupted run

Datasets are read from the folders beside this file (see DATASET_FILES).
Runs are spread over 4 GPU worker processes (--workers). They share the GPUs that are
present, so on a single DGX Spark all four use cuda:0.
Client training, aggregation and evaluation run on the GPU. The exact optimal-transport
linear program inside the curvature step runs on the CPU (SciPy HiGHS).

Output: results/tables (CSV + Markdown), results/figures (PNG + PDF), results/SUMMARY.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import torch
from scipy import sparse, stats
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CODE_TAG = "gpu-3"   # bumped for cosine graph, signed curvature drift, EMA direction drift, decoupled trust_threshold
CACHE_TAG = "data-3" # bumped for conflicts_dropped tracking in dataset metadata

# Optional plotting – script still runs if matplotlib is missing
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

DATASETS = ["NF-ToN-IoT-v2", "Edge-IIoTset", "CICIoT2023", "WUSTL-IIoT-2021"]

# Source files, relative to --data-dir. NF-ToN-IoT-v2 is the NetFlow version of ToN-IoT (parquet),
# CICIoT2023 three parts. Edge-IIoTset uses the authors' ML-ready file, which holds all 15 classes.
DATASET_FILES = {
    "NF-ToN-IoT-v2": ["**/[Nn][Ff]-[Tt]o[Nn]-I[Oo]T-[Vv]2.parquet"],
    "Edge-IIoTset": ["Custom-Dataset-EdgeIOT/ML-EdgeIIoT-dataset.csv"],
    "CICIoT2023": [f"cic iot 23/CICIOT23/{p}/{p}.csv" for p in ("train", "validation", "test")],
    "WUSTL-IIoT-2021": ["wustl_iiot_2021/wustl_iiot_2021.csv"],
}

LABEL_SPEC = {
    "NF-ToN-IoT-v2": dict(label="Attack", benign="Benign",
                          drop=["Label", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT"]),
    "Edge-IIoTset": dict(label="Attack_type", benign="Normal",
                         drop=["Attack_label", "frame.time", "ip.src_host", "ip.dst_host",
                               "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
                               "http.file_data", "http.request.full_uri",
                               "tcp.options", "tcp.payload", "mqtt.msg"]),
    "CICIoT2023": dict(label="category", benign="Benign", drop=["label"]),
    "WUSTL-IIoT-2021": dict(label="Traffic", benign="normal",
                            drop=["Target", "StartTime", "LastTime", "SrcAddr", "DstAddr",
                                  "sIpId", "dIpId"]),
}

METHODS = ["FedAvg", "Median", "TrimmedMean", "RFA", "MultiKrum", "FoolsGold",
           "FLTrust", "StaticCurvature", "GeoTemp-ZTFL", "ClipOnly"]
ABLATIONS = ["Full", "CCT-only", "NP-only", "StaticCurvature-soft",
             "No-smoothing", "Additive-fusion", "HardExclusion"]
ATTACKS = ["backdoor", "onoff", "norm_constrained", "labelflip"]


@dataclass(frozen=True)
class ExpConfig:
    n_clients: int = 20
    mal_fraction: float = 0.2
    n_rounds: int = 20
    local_epochs: int = 1
    hidden: tuple = (128, 64)
    lr: float = 0.05
    momentum: float = 0.9
    batch: int = 256
    alpha: float = 0.3
    k_nn: int = 5
    metric: str = "cosine"
    window: int = 3
    beta: float = 0.7
    trust_floor: float = 0.05
    trust_threshold: float = 0.70
    deadzone: float = 0.25
    cct_sign: int = 1
    lazy: float = 0.1
    trigger_features: int = 4
    trigger_value: float = 3.0
    poison_frac: float = 0.3
    onset_lo: int = 4
    onset_hi: int = 8
    attack: str = "backdoor"
    max_rows: int = 200_000
    fltrust_root: int = 500
    np_sign: int = 1          # +1 penalises high persistence (original), -1 penalises unstable neighbourhoods
    fusion: str = "min"       # "min" = conjunctive (original), "mean" = additive

    @property
    def n_malicious(self) -> int:
        return int(round(self.mal_fraction * self.n_clients))


# ------------------------------------------------------------------ data
@dataclass
class Data:
    X: np.ndarray
    y: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    n_classes: int
    cont_idx: np.ndarray
    meta: dict = field(default_factory=dict)

    def gpu(self):
        """Tensors on this worker's GPU: train + validation rows, and test rows."""
        if getattr(self, "_gpu", None) is None:
            self._gpu = (torch.as_tensor(np.vstack([self.X, self.X_val]), device=DEVICE),
                         torch.as_tensor(self.X_test, device=DEVICE))
        return self._gpu


def dataset_files(name: str, data_dir: Path) -> List[Path]:
    files = [p for pat in DATASET_FILES[name] for p in sorted(data_dir.glob(pat))]
    if name == "NF-ToN-IoT-v2":
        files = files[:1]   # one copy only, if the file exists in several folders
    if not files:
        raise FileNotFoundError(f"{name}: nothing matches {DATASET_FILES[name]} under {data_dir}")
    return files


def cic_category(label: str) -> str:
    """Map the 34 CICIoT2023 labels to the 8 standard categories."""
    v = label.strip()
    if v == "BenignTraffic":
        return "Benign"
    for prefix in ("DDoS", "DoS", "Mirai", "Recon"):
        if v.startswith(prefix + "-"):
            return prefix
    table = {"VulnerabilityScan": "Recon", "MITM-ArpSpoofing": "Spoofing",
             "DNS_Spoofing": "Spoofing", "DictionaryBruteForce": "BruteForce",
             "SqlInjection": "Web", "BrowserHijacking": "Web", "CommandInjection": "Web",
             "XSS": "Web", "Backdoor_Malware": "Web", "Uploading_Attack": "Web"}
    if v not in table:
        raise ValueError(f"CICIoT2023: unknown label '{v}'")
    return table[v]


def read_raw(name: str, files: List[Path]):
    """Read every file of a dataset. Dropped columns are skipped while reading."""
    import pandas as pd

    spec = LABEL_SPEC[name]
    skip = set(spec["drop"]) - ({"label"} if name == "CICIoT2023" else set())
    frames, info = [], []
    for p in files:
        if p.suffix == ".parquet":
            d = pd.read_parquet(p)
            d = d.drop(columns=[c for c in d.columns if c in skip])
            if name == "NF-ToN-IoT-v2" and "Attack" in d.columns:
                d["Attack"] = d["Attack"].astype(str)
        else:
            d = pd.read_csv(p, low_memory=False, usecols=lambda c: c not in skip)
        if name == "CICIoT2023":
            lab = d.pop("label").astype(str)
            d["category"] = lab.map({v: cic_category(v) for v in lab.unique()})
        info.append(dict(dataset=name, file=p.name, raw_rows=len(d)))
        frames.append(d)
    return pd.concat(frames, ignore_index=True), info


def load_real(name: str, data_dir: Path, max_rows: int, split_seed: int = 2026) -> Data:
    spec = LABEL_SPEC[name]
    df, info = read_raw(name, dataset_files(name, data_dir))
    n_raw = len(df)
    if spec["label"] not in df.columns:
        raise KeyError(f"{name}: label column '{spec['label']}' missing; edit LABEL_SPEC.")
    df = df.replace([np.inf, -np.inf], np.nan).drop_duplicates().reset_index(drop=True)
    n_after_exact_dedup = len(df)
    n_exact_dups_dropped = n_raw - n_after_exact_dedup
    feats = [c for c in df.columns if c != spec["label"]]
    df = df[~df.duplicated(subset=feats, keep=False)].reset_index(drop=True)
    n_clean = len(df)
    n_conflicts_dropped = n_after_exact_dedup - n_clean
    if name == "NF-ToN-IoT-v2":
        info[0]["rows_after_dedup"] = n_clean
    rng = np.random.RandomState(split_seed)
    if len(df) > max_rows:
        df = df.iloc[rng.choice(len(df), max_rows, replace=False)].reset_index(drop=True)

    labels = df.pop(spec["label"]).astype(str).str.strip()
    benign = [v for v in labels.unique() if v.lower() == spec["benign"].lower()]
    if not benign:
        raise ValueError(f"{name}: benign value '{spec['benign']}' not found.")
    classes = benign + sorted(v for v in labels.unique() if v != benign[0])
    y = labels.map({c: i for i, c in enumerate(classes)}).to_numpy()

    tr, va, te = [], [], []
    for c in range(len(classes)):
        idx = rng.permutation(np.flatnonzero(y == c))
        a, b = int(0.7 * len(idx)), int(0.8 * len(idx))
        tr += list(idx[:a]); va += list(idx[a:b]); te += list(idx[b:])
    tr, va, te = map(np.array, (tr, va, te))

    num = df.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in df.columns if c not in num]
    blocks, n_cont, used = [], 0, []
    for c in num:
        v = df[c].to_numpy(dtype=np.float64)
        med = np.nanmedian(v[tr]) if np.isfinite(v[tr]).any() else 0.0
        v = np.where(np.isnan(v), med, v)
        if v[tr].min() >= 0 and stats.skew(v[tr]) > 2:
            v = np.log1p(np.clip(v, 0, None))
        sd = v[tr].std()
        if not np.isfinite(sd) or sd < 1e-9:
            continue
        blocks.append(np.clip((v - v[tr].mean()) / sd, -5, 5)[:, None])
        n_cont += 1
        used.append(c)
    for c in cat:
        s = df[c].astype(str)
        for value in s.iloc[tr].value_counts().index[:12]:
            blocks.append((s == value).to_numpy(dtype=np.float64)[:, None])
    X = np.hstack(blocks).astype(np.float32)
    meta = dict(files=info, raw_rows=n_raw, exact_dups_dropped=n_exact_dups_dropped,
                conflicts_dropped=n_conflicts_dropped, rows_after_dedup=n_clean,
                used_rows=len(df), features=X.shape[1], classes=classes,
                trigger_columns=used[:4],
                class_counts={c: int((y == i).sum()) for i, c in enumerate(classes)})
    return Data(X[tr], y[tr], X[va], y[va], X[te], y[te], len(classes), np.arange(n_cont), meta)


def load_synthetic(name: str, seed: int = 0) -> Data:
    d, C = {"NF-ToN-IoT-v2": (32, 10), "Edge-IIoTset": (40, 15),
            "CICIoT2023": (36, 8), "WUSTL-IIoT-2021": (30, 5)}[name]
    rng = np.random.RandomState(seed)
    means = rng.randn(C, d) * 0.8
    prior = 1.0 / np.arange(1, C + 1); prior /= prior.sum()

    def draw(n):
        y = rng.choice(C, size=n, p=prior)
        return (means[y] + rng.randn(n, d)).astype(np.float32), y

    Xtr, ytr = draw(12000); Xv, yv = draw(1000); Xt, yt = draw(3000)
    return Data(Xtr, ytr, Xv, yv, Xt, yt, C, np.arange(d))


def dirichlet_partition(y, n_clients, alpha, rng, min_size=32):
    # successful draws are unchanged; only hard cases (small alpha, skewed labels) need more tries
    for _ in range(10_000):
        parts = [[] for _ in range(n_clients)]
        for c in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == c))
            cuts = (np.cumsum(rng.dirichlet([alpha] * n_clients))[:-1] * len(idx)).astype(int)
            for k, piece in enumerate(np.split(idx, cuts)):
                parts[k].extend(piece.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(p) for p in parts]
    raise RuntimeError("Could not build a partition; raise alpha or reduce clients.")


# ------------------------------------------------------------------ model
class MLP:
    """MLP whose clients are trained together on the GPU (batched SGD with momentum).

    Every client keeps its own weights, momentum and mini-batch order, so the result
    is the same as training the clients one after another.
    """
    def __init__(self, d, hidden, C, seed=0):
        rng = np.random.RandomState(seed)
        dims = [d, *hidden, C]
        self.shapes, chunks = [], []
        for i in range(len(dims) - 1):
            w = rng.randn(dims[i], dims[i + 1]) * np.sqrt(2.0 / dims[i])
            self.shapes += [(dims[i], dims[i + 1]), (dims[i + 1],)]
            chunks += [w.ravel(), np.zeros(dims[i + 1])]
        self.theta = np.concatenate(chunks).astype(np.float32)

    def _unpack(self, W):
        out, o = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(W[:, o:o + n].view(len(W), *s))
            o += n
        return out

    @torch.no_grad()
    def predict(self, X, theta):
        p = [q[0] for q in self._unpack(theta[None])]
        h = X
        for i in range(0, len(p), 2):
            h = h @ p[i] + p[i + 1]
            if i < len(p) - 2:
                h = h.relu()
        return h.argmax(dim=1).cpu().numpy()

    @torch.no_grad()
    def local_updates(self, theta, jobs, X_all, feats, cfg):
        B, S = cfg.batch, len(jobs)
        steps = np.array([sum(-(-len(p) // B) for p in j["perms"]) for j in jobs])
        order = np.argsort(-steps, kind="stable")
        T = int(steps.max())
        idx = np.zeros((S, T, B), dtype=np.int64)
        lab = np.zeros((S, T, B), dtype=np.int64)
        trg = np.zeros((S, T, B), dtype=bool)
        msk = np.zeros((S, T, B), dtype=np.float32)
        for r, j in enumerate(order):
            job, pos = jobs[j], 0
            for perm in job["perms"]:
                n = len(perm)
                t = -(-n // B)
                idx[r, pos:pos + t].reshape(-1)[:n] = job["idx"][perm]
                lab[r, pos:pos + t].reshape(-1)[:n] = job["y"][perm]
                if job["trig"] is not None:
                    trg[r, pos:pos + t].reshape(-1)[:n] = job["trig"][perm]
                msk[r, pos:pos + t].reshape(-1)[:n] = 1.0
                pos += t
        has_trigger = bool(trg.any())
        msk = msk / np.maximum(msk.sum(axis=2, keepdims=True), 1.0)
        idx, lab, trg, msk = (torch.as_tensor(a, device=DEVICE) for a in (idx, lab, trg, msk))
        ft = torch.as_tensor(np.asarray(feats), device=DEVICE, dtype=torch.long)

        W = theta.repeat(S, 1)
        V = torch.zeros_like(W)
        p, v = self._unpack(W), self._unpack(V)
        active = [(steps > t).sum().item() for t in range(T)]
        for t in range(T):
            a = active[t]
            Xb = X_all[idx[:a, t]]
            if has_trigger:
                Xb[..., ft] = torch.where(trg[:a, t][..., None],
                                          torch.full_like(Xb[..., ft], cfg.trigger_value), Xb[..., ft])
            acts = [Xb]
            for i in range(0, len(p), 2):
                h = torch.baddbmm(p[i + 1][:a, None, :], acts[-1], p[i][:a])
                acts.append(h.relu() if i < len(p) - 2 else h)
            delta = torch.softmax(acts[-1], dim=-1)
            delta.scatter_add_(2, lab[:a, t][..., None], torch.full_like(delta[..., :1], -1.0))
            delta = delta * msk[:a, t][..., None]
            grads = [None] * len(p)
            for i in range(len(p) - 2, -1, -2):
                layer = i // 2
                grads[i] = acts[layer].transpose(1, 2) @ delta
                grads[i + 1] = delta.sum(dim=1)
                if layer > 0:
                    delta = (delta @ p[i][:a].transpose(1, 2)) * (acts[layer] > 0)
            for vi, pi, gi in zip(v, p, grads):
                vi[:a].mul_(cfg.momentum).add_(gi)
                pi[:a].sub_(vi[:a], alpha=cfg.lr)
        out = torch.empty_like(W)
        out[torch.as_tensor(order, device=DEVICE)] = W - theta
        return out


def make_job(idx, y, cfg, rng, trig=None):
    return dict(idx=idx, y=y, trig=trig,
                perms=[rng.permutation(len(y)) for _ in range(cfg.local_epochs)])


# ------------------------------------------------------------------ attacks
def stamp(X, feats, value):
    X = X.clone()
    X[:, torch.as_tensor(np.asarray(feats), device=X.device, dtype=torch.long)] = value
    return X


def poison(idx, y, cfg, rng):
    """Append triggered copies of poison_frac of the client's rows, relabelled as benign."""
    pick = rng.choice(len(y), max(1, int(cfg.poison_frac * len(y))), replace=False)
    trig = np.concatenate([np.zeros(len(y), dtype=bool), np.ones(len(pick), dtype=bool)])
    return (np.concatenate([idx, idx[pick]]),
            np.concatenate([y, np.zeros(len(pick), dtype=y.dtype)]), trig)


# ------------------------------------------------------------------ geometry
def median0(X):
    """Median along dim 0, averaging the middle pair as numpy does."""
    S, n = torch.sort(X, dim=0).values, len(X)
    return 0.5 * (S[(n - 1) // 2] + S[n // 2])


def weighted_sum(U, w):
    w = torch.as_tensor(np.asarray(w, dtype=np.float64), device=U.device)
    return (U.double() * (w / w.sum())[:, None]).sum(dim=0)


def median_clip(U):
    norms = torch.linalg.norm(U, dim=1)
    return U * torch.clamp(median0(norms) / (norms + 1e-12), max=1.0)[:, None]


def pairwise(U, metric):
    """K x K client distances, computed on the GPU in double precision."""
    U = U.double()
    if metric == "cosine":
        u = U / (torch.linalg.norm(U, dim=1, keepdim=True) + 1e-12)
        D = torch.arccos(torch.clamp(u @ u.T, -1, 1))
    else:
        D = torch.cdist(U, U, compute_mode="donot_use_mm_for_euclid_dist")
    D = D.cpu().numpy()
    np.fill_diagonal(D, 0.0)
    return D


def knn(D, k):
    K = len(D)
    k = min(k, K - 1)
    out = []
    for i in range(K):
        order = np.argsort(D[i], kind="stable")
        out.append([j for j in order if j != i][:k])
    return out


def wasserstein1(a, b, cost):
    n, m = len(a), len(b)
    A = sparse.vstack([sparse.kron(sparse.eye(n), np.ones((1, m))),
                       sparse.kron(np.ones((1, n)), sparse.eye(m))]).tocsr()
    res = linprog(cost.ravel(), A_eq=A, b_eq=np.concatenate([a, b]),
                  bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.fun


def node_curvature(D, nbrs, lazy):
    K = len(D)
    adj = np.zeros((K, K), dtype=bool)
    for i, ns in enumerate(nbrs):
        adj[i, ns] = True
        adj[ns, i] = True
    scale = np.median(D[adj]) + 1e-12
    L = np.where(adj, np.maximum(D / scale, 1e-9), 0.0)
    G = shortest_path(sparse.csr_matrix(L), directed=False)

    measures = []
    for i in range(K):
        sup = np.flatnonzero(adj[i])
        w = np.exp(-L[i, sup])
        mass = (1 - lazy) * w / w.sum()
        measures.append((np.append(sup, i), np.append(mass, lazy)))

    total, count = np.zeros(K), np.zeros(K)
    for i, j in zip(*np.nonzero(np.triu(adj, 1))):
        (si, a), (sj, b) = measures[i], measures[j]
        kappa = 1.0 - wasserstein1(a, b, G[np.ix_(si, sj)]) / G[i, j]
        total[[i, j]] += kappa
        count[[i, j]] += 1
    return total / np.maximum(count, 1)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def robust_z(x, floor):
    med = np.median(x)
    return (x - med) / (1.4826 * np.median(np.abs(x - med)) + floor)


# ------------------------------------------------------------------ GeoTemp-ZTFL
@dataclass
class GeoState:
    curv: List[np.ndarray] = field(default_factory=list)
    nbrs: List[list] = field(default_factory=list)
    ema_u: Optional[torch.Tensor] = None
    trust: Optional[np.ndarray] = None
    chain: str = "0" * 64


def geotemp(U, st: GeoState, cfg: ExpConfig, mode="Full"):
    K = len(U)
    if st.trust is None:
        st.trust = np.ones(K)
    t0 = time.perf_counter()
    Uc = median_clip(U)
    D = pairwise(Uc, cfg.metric)
    nb = knn(D, cfg.k_nn)
    t1 = time.perf_counter()
    c = node_curvature(D, nb, cfg.lazy)
    t2 = time.perf_counter()
    st.curv = (st.curv + [c])[-(cfg.window + 1):]
    st.nbrs = (st.nbrs + [nb])[-(cfg.window + 1):]

    # Cosine directional drift against each client's own EMA update history
    Uc_d = Uc.double()
    Uc_n = Uc_d / (torch.linalg.norm(Uc_d, dim=1, keepdim=True) + 1e-12)
    if st.ema_u is None:
        dir_drift = np.zeros(K)
        st.ema_u = Uc_n.clone()
    else:
        cos_sim = (Uc_n * st.ema_u).sum(dim=1).clamp(-1.0, 1.0)
        dir_drift = (1.0 - cos_sim).cpu().numpy()
        ema_next = 0.7 * st.ema_u + 0.3 * Uc_n
        st.ema_u = ema_next / (torch.linalg.norm(ema_next, dim=1, keepdim=True) + 1e-12)

    z_cct = z_np = z_dir = np.zeros(K)
    cct = np.zeros(K)
    persist = np.ones(K)
    if len(st.curv) >= 2:
        # Signed temporal curvature drift combined with EMA directional drift
        cct = np.median(np.diff(np.stack(st.curv), axis=0), axis=0)
        persist = np.mean([[jaccard(a[i], b[i]) for i in range(K)]
                           for a, b in zip(st.nbrs[1:], st.nbrs[:-1])], axis=0)
        z_cct = robust_z(cct, 0.02)
        z_np = robust_z(persist, 0.05)
        z_dir = robust_z(dir_drift, 0.05)
    p_cct = np.maximum(cfg.cct_sign * z_cct, 0)
    p_np = np.maximum(cfg.np_sign * z_np, 0)
    p_dir = np.maximum(z_dir, 0)

    if mode == "CCT-only":
        s = p_cct
    elif mode == "NP-only":
        s = p_np
    elif mode == "StaticCurvature-soft":
        s = np.maximum(robust_z(-c, 0.02), 0)
    elif mode == "Additive-fusion" or (mode != "HardExclusion" and cfg.fusion == "mean"):
        s = (p_cct + p_np + p_dir) / 3.0
    else:
        s = (p_cct + p_np + p_dir) / 3.0 if cfg.fusion == "mean" else np.minimum(np.maximum(p_cct, p_dir), p_np)

    target = 1.0 / (1.0 + np.maximum(s - cfg.deadzone, 0))
    beta = 0.0 if mode == "No-smoothing" else cfg.beta
    st.trust = np.clip(beta * st.trust + (1 - beta) * target, cfg.trust_floor, 1.0)
    flagged = st.trust < cfg.trust_threshold

    if mode == "HardExclusion":
        limit = (K - 1) // 2
        order = np.argsort(st.trust)
        drop = [i for i in order[:limit] if flagged[i]]
        weights = np.ones(K)
        weights[drop] = 0.0
        flagged = weights == 0
    else:
        weights = st.trust
    agg = weighted_sum(Uc, weights)

    h = hashlib.sha256()
    for block in (st.chain.encode(), U.cpu().numpy().tobytes(), weights.tobytes(), agg.cpu().numpy().tobytes()):
        h.update(block)
    st.chain = h.hexdigest()
    t3 = time.perf_counter()
    info = dict(s=s, flagged=flagged, cct=cct, np=persist, dir_drift=dir_drift, curv=c,
                t_graph=(t1 - t0) * 1e3, t_curv=(t2 - t1) * 1e3, t_total=(t3 - t0) * 1e3)
    return agg.float(), info


# ------------------------------------------------------------------ baselines
def trimmed_mean(U, trim=0.2):
    n = int(trim * len(U))
    return torch.sort(U, dim=0).values[n:len(U) - n].mean(dim=0)


def geometric_median(U, iters=10, eps=1e-6):
    z = U.mean(dim=0)
    for _ in range(iters):
        w = 1.0 / torch.clamp(torch.linalg.norm(U - z, dim=1), min=eps)
        z = (U * (w / w.sum())[:, None]).sum(dim=0)
    return z


def multi_krum(U, f):
    K = len(U)
    D2 = pairwise(U, "euclidean") ** 2
    m = max(1, K - f - 2)
    scores = np.sort(D2, axis=1)[:, 1:m + 1].sum(axis=1)
    keep = np.argsort(scores)[:max(1, K - f)]
    flagged = np.ones(K, dtype=bool)
    flagged[keep] = False
    return U[torch.as_tensor(keep, device=U.device)].mean(dim=0), flagged


def foolsgold(U, history):
    h = history / (torch.linalg.norm(history, dim=1, keepdim=True) + 1e-12)
    cs = (h @ h.T).cpu().numpy()
    np.fill_diagonal(cs, 0)
    v = cs.max(axis=1)
    ratio = np.where(v[:, None] < v[None, :], v[:, None] / (v[None, :] + 1e-12), 1.0)
    cs = cs * ratio
    w = np.clip(1 - cs.max(axis=1), 0, 1)
    w = w / (w.max() + 1e-12)
    w = np.clip(w, 1e-6, 0.99)
    w = np.clip(np.log(w / (1 - w)) + 0.5, 0, 1)
    if w.sum() == 0:
        return torch.zeros_like(U[0]), w < 0.5
    return weighted_sum(U, w), w < 0.5


def fltrust(U, root):
    nr = torch.linalg.norm(root) + 1e-12
    nu = torch.linalg.norm(U, dim=1) + 1e-12
    ts = torch.clamp((U @ root) / (nu * nr), min=0).cpu().numpy()
    if ts.sum() == 0:
        return torch.zeros_like(root), ts == 0
    return weighted_sum(U * (nr / nu)[:, None], ts), ts == 0


# ------------------------------------------------------------------ metrics
def classification_metrics(y, p, C, rare):
    rec, f1 = [], []
    for c in range(C):
        tp = np.sum((p == c) & (y == c))
        support, predicted = np.sum(y == c), np.sum(p == c)
        if support == 0:
            continue
        r = tp / support
        pr = tp / predicted if predicted else 0.0
        rec.append(r)
        f1.append(2 * pr * r / (pr + r) if pr + r else 0.0)
    rr = [np.mean(p[y == c] == c) for c in rare if np.any(y == c)]
    return dict(accuracy=float(np.mean(p == y)), balanced_accuracy=float(np.mean(rec)),
                macro_f1=float(np.mean(f1)),
                rare_recall=float(np.mean(rr)) if rr else float("nan"))


def auc(score, positive):
    pos, neg = score[positive], score[~positive]
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


# ------------------------------------------------------------------ one run
def run(data: Data, method: str, cfg: ExpConfig, seed: int, mode="Full",
        attackers=True, collect_traj=False):
    rng_part, rng_adv, rng_train = (np.random.RandomState(seed * 10 + i) for i in range(3))
    K = cfg.n_clients
    parts = dirichlet_partition(data.y, K, cfg.alpha, rng_part)
    mal = np.zeros(K, dtype=bool)
    mal[rng_adv.choice(K, cfg.n_malicious, replace=False)] = True
    onset = int(rng_adv.randint(cfg.onset_lo, cfg.onset_hi + 1))
    feats = data.cont_idx[:cfg.trigger_features]
    X_all, X_test = data.gpu()
    model = MLP(data.X.shape[1], cfg.hidden, data.n_classes, seed)
    theta = torch.as_tensor(model.theta, device=DEVICE)
    attack_rows = data.y_test != 0
    trig = stamp(X_test[torch.as_tensor(attack_rows, device=DEVICE)], feats, cfg.trigger_value)
    st, hist, times = GeoState(), None, []
    tpr, fpr, signal_auc = [], [], defaultdict(list)
    traj, curve = [], []

    for t in range(cfg.n_rounds):
        jobs, main_of, clean_of = [], [], {}
        for k in range(K):
            idx, y, tr = parts[k], data.y[parts[k]], None
            active = attackers and mal[k] and t >= onset
            if active and cfg.attack == "onoff" and (t - onset) % 2:
                active = False
            if active:
                if cfg.attack == "labelflip":
                    y = np.zeros_like(y)
                else:
                    if cfg.attack == "norm_constrained":
                        clean_of[k] = len(jobs)
                        jobs.append(make_job(idx, y, cfg, rng_train))
                    idx, y, tr = poison(idx, y, cfg, rng_adv)
            main_of.append(len(jobs))
            jobs.append(make_job(idx, y, cfg, rng_train, tr))
        if method == "FLTrust":
            pick = np.random.RandomState(seed).choice(len(data.y_val), min(cfg.fltrust_root, len(data.y_val)),
                                                      replace=False)
            jobs.append(make_job(len(data.y) + pick, data.y_val[pick], cfg, rng_train))
        O = model.local_updates(theta, jobs, X_all, feats, cfg)
        U = O[torch.as_tensor(main_of, device=DEVICE)]
        for k, c in clean_of.items():
            u = 0.5 * U[k] + 0.5 * O[c]
            U[k] = u * torch.clamp(torch.linalg.norm(O[c]) / (torch.linalg.norm(u) + 1e-12), max=1.0)

        flagged = None
        if method == "FedAvg":
            agg = U.mean(dim=0)
        elif method == "ClipOnly":   # mean of median-clipped updates, no trust scores
            agg = median_clip(U).mean(dim=0)
        elif method == "Median":
            agg = median0(U)
        elif method == "TrimmedMean":
            agg = trimmed_mean(U)
        elif method == "RFA":
            agg = geometric_median(U)
        elif method == "MultiKrum":
            agg, flagged = multi_krum(U, cfg.n_malicious)
        elif method == "FoolsGold":
            hist = U.clone() if hist is None else hist + U
            agg, flagged = foolsgold(U, hist)
        elif method == "FLTrust":
            agg, flagged = fltrust(U, O[-1])
        elif method == "StaticCurvature":
            Uc = median_clip(U)
            D = pairwise(Uc, cfg.metric)
            c = node_curvature(D, knn(D, cfg.k_nn), cfg.lazy)
            flagged = np.zeros(K, dtype=bool)
            flagged[np.argsort(c)[:cfg.n_malicious]] = True
            agg = weighted_sum(Uc, ~flagged)
        elif method == "GeoTemp-ZTFL":
            agg, info = geotemp(U, st, cfg, mode)
            flagged = info["flagged"]
            times.append((info["t_graph"], info["t_curv"], info["t_total"]))
            if attackers and t >= onset:
                signal_auc["cct"].append(auc(info["cct"], mal))
                signal_auc["np"].append(auc(info["np"], mal))
                signal_auc["neg_curv"].append(auc(-info["curv"], mal))
            if collect_traj:
                traj.append(dict(round=t, onset=onset, **{
                    f"{a}_{b}": float(np.mean(info[c][g])) if g.any() else float("nan")
                    for a, c in (("cct", "cct"), ("np", "np"), ("curv", "curv"))
                    for b, g in (("h", ~mal), ("m", mal))}))
        else:
            raise ValueError(method)

        if attackers and flagged is not None and t >= onset and mal.any():
            tpr.append(flagged[mal].mean())
            fpr.append(flagged[~mal].mean())
        theta = theta + agg.float()
        if collect_traj:
            curve.append(dict(round=t, onset=onset,
                              accuracy=float(np.mean(model.predict(X_test, theta) == data.y_test)),
                              asr=float(np.mean(model.predict(trig, theta) == 0))))

    counts = np.bincount(data.y, minlength=data.n_classes)
    rare = np.flatnonzero(counts / counts.sum() < 0.05)
    if len(rare) == 0:
        rare = np.argsort(counts)[:1]
    res = classification_metrics(data.y_test, model.predict(X_test, theta), data.n_classes, rare)
    res["asr"] = float(np.mean(model.predict(trig, theta) == 0))
    # share of unmodified attack rows predicted benign (the meaningful measure for label flipping)
    res["miss_rate"] = float(np.mean(model.predict(X_test, theta)[attack_rows] == 0))
    res["tpr"] = float(np.mean(tpr)) if tpr else float("nan")
    res["fpr"] = float(np.mean(fpr)) if fpr else float("nan")
    if times:
        res["t_graph_ms"], res["t_curv_ms"], res["t_total_ms"] = map(float, np.mean(times, axis=0))
    for key, vals in signal_auc.items():
        res[f"auc_{key}"] = float(np.mean(vals))
    res["audit_head"] = st.chain
    if collect_traj:
        res["_traj"], res["_curve"] = traj, curve
    return res


def run_with_reference(data, method, cfg, seed, mode="Full", collect_traj=False):
    res = run(data, method, cfg, seed, mode, collect_traj=collect_traj)
    res["asr_no_attack"] = run(data, method, cfg, seed, mode, attackers=False)["asr"]
    return res


# ------------------------------------------------------------------ statistics
def summarise(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, items in sorted(groups.items()):
        row = dict(zip(keys, key), n=len(items))
        for m, v in items[0].items():
            if isinstance(v, float) or (isinstance(v, (int, np.floating)) and not isinstance(v, bool)):
                vals = np.array([it[m] for it in items if isinstance(it.get(m), (int, float, np.floating))],
                                dtype=float)
                vals = vals[~np.isnan(vals)]
                row[f"{m}_mean"] = float(vals.mean()) if len(vals) else None
                row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else None
        out.append(row)
    return out


def holm(p):
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_tests(rows, metric="asr", ref="GeoTemp-ZTFL"):
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        table = defaultdict(dict)
        for r in rows:
            if r["dataset"] == ds:
                table[r["method"]][r["seed"]] = r[metric]
        block = []
        for m in table:
            seeds = sorted(set(table[m]) & set(table[ref]))
            if m == ref or len(seeds) < 2:
                continue
            a = np.array([table[ref][s] for s in seeds])
            b = np.array([table[m][s] for s in seeds])
            p_t = float(stats.ttest_rel(a, b).pvalue) if np.std(a - b) > 0 else 1.0
            p_w = float(stats.wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
            block.append(dict(dataset=ds, method=m, n=len(seeds),
                              mean_diff=float((a - b).mean()), p_t=p_t, p_wilcoxon=p_w))
        if block:
            for row, adj in zip(block, holm(np.array([r["p_t"] for r in block]))):
                row["p_t_holm"] = float(adj)
        out += block
    return out


def calibrate_deadzone(data, cfg, seeds):
    scores, X_all = [], data.gpu()[0]
    for seed in seeds:
        rng = np.random.RandomState(seed * 10)
        parts = dirichlet_partition(data.y, cfg.n_clients, cfg.alpha, rng)
        model = MLP(data.X.shape[1], cfg.hidden, data.n_classes, seed)
        theta, st = torch.as_tensor(model.theta, device=DEVICE), GeoState()
        for _ in range(cfg.n_rounds):
            U = model.local_updates(theta, [make_job(p, data.y[p], cfg, rng) for p in parts],
                                    X_all, data.cont_idx[:1], cfg)
            agg, info = geotemp(U, st, cfg)
            scores += info["s"].tolist()
            theta = theta + agg
    return float(np.quantile(scores, 0.95))


# ------------------------------------------------------------------ export helpers
def save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    print("wrote", path)


def _fmt(v, prec=4):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.{prec}f}"
    return str(v)


def write_table_csv(rows: List[dict], path: Path, columns: Optional[List[str]] = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    cols = columns or list(rows[0].keys())
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(_fmt(r.get(c), 6) for c in cols))
    path.write_text("\n".join(lines) + "\n")
    print("wrote", path)


def write_table_md(rows: List[dict], path: Path, columns: Optional[List[str]] = None, title: str = ""):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    cols = columns or list(rows[0].keys())
    lines = []
    if title:
        lines.append(f"# {title}\n")
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n")
    print("wrote", path)


def export_table5(screen_rows, out_dir: Path):
    """Table 5 – Attacker-ranking AUC of static curvature, CCT and NP."""
    groups = defaultdict(list)
    for r in screen_rows:
        groups[r["dataset"]].append(r)
    rows = []
    for ds in sorted(groups):
        items = groups[ds]
        def mean_key(k):
            vals = [it[k] for it in items if k in it and isinstance(it[k], (int, float))]
            return float(np.mean(vals)) if vals else None
        rows.append(dict(
            dataset=ds,
            auc_neg_curv=mean_key("auc_neg_curv"),
            auc_cct=mean_key("auc_cct"),
            auc_np=mean_key("auc_np"),
            n=len(items),
        ))
    cols = ["dataset", "auc_neg_curv", "auc_cct", "auc_np", "n"]
    write_table_csv(rows, out_dir / "table5_attacker_ranking_auc.csv", cols)
    write_table_md(rows, out_dir / "table5_attacker_ranking_auc.md", cols,
                   "Table 5. Attacker-ranking AUC of static curvature, CCT and NP")


def export_table6(summary, out_dir: Path):
    """Table 6 – Utility metrics under continuous backdoor."""
    cols = ["dataset", "method", "n",
            "accuracy_mean", "accuracy_std",
            "balanced_accuracy_mean", "balanced_accuracy_std",
            "macro_f1_mean", "macro_f1_std",
            "rare_recall_mean", "rare_recall_std"]
    write_table_csv(summary, out_dir / "table6_utility.csv", cols)
    write_table_md(summary, out_dir / "table6_utility.md", cols,
                   "Table 6. Accuracy, balanced accuracy, macro-F1 and rare-class recall")


def export_table7(summary, tests, out_dir: Path):
    """Table 7 – ASR, TPR, FPR + Holm tests."""
    cols = ["dataset", "method", "n",
            "asr_mean", "asr_std", "asr_no_attack_mean",
            "tpr_mean", "tpr_std", "fpr_mean", "fpr_std"]
    write_table_csv(summary, out_dir / "table7_asr_tpr_fpr.csv", cols)
    write_table_md(summary, out_dir / "table7_asr_tpr_fpr.md", cols,
                   "Table 7. Attack success rate, TPR and FPR")
    tcols = ["dataset", "method", "n", "mean_diff", "p_t", "p_wilcoxon", "p_t_holm"]
    write_table_csv(tests, out_dir / "table7_paired_tests_asr.csv", tcols)
    write_table_md(tests, out_dir / "table7_paired_tests_asr.md", tcols,
                   "Table 7 (cont.). Paired tests on ASR vs GeoTemp-ZTFL (Holm-corrected)")


def export_table8(ablation, out_dir: Path):
    """Table 8 – Ablations."""
    cols = ["dataset", "method", "n",
            "asr_mean", "asr_std", "accuracy_mean", "macro_f1_mean",
            "tpr_mean", "fpr_mean", "rare_recall_mean"]
    write_table_csv(ablation, out_dir / "table8_ablation.csv", cols)
    write_table_md(ablation, out_dir / "table8_ablation.md", cols,
                   "Table 8. Contribution of CCT, NP, conjunctive fusion, smoothing, soft weighting")


def export_table9(attacks, out_dir: Path):
    """Table 9 – Attack types."""
    cols = ["dataset", "attack", "method", "n",
            "asr_mean", "asr_std", "miss_rate_mean", "miss_rate_std", "accuracy_mean", "tpr_mean", "fpr_mean"]
    write_table_csv(attacks, out_dir / "table9_attacks.csv", cols)
    write_table_md(attacks, out_dir / "table9_attacks.md", cols,
                   "Table 9. Performance under on-off, norm-constrained and label-flipping attacks")


def export_table10(cross, out_dir: Path):
    """Table 10 – Cross-dataset calibration."""
    cols = ["source", "target", "n", "deadzone_mean",
            "asr_mean", "asr_std", "accuracy_mean", "tpr_mean", "fpr_mean"]
    write_table_csv(cross, out_dir / "table10_cross_dataset.csv", cols)
    write_table_md(cross, out_dir / "table10_cross_dataset.md", cols,
                   "Table 10. Performance when dead zone calibrated on one dataset is applied to others")


def plot_fig2_trajectories(traj_by_ds: Dict[str, List[dict]], fig_dir: Path):
    """Figure 2 – Round-by-round CCT and NP for honest vs malicious clients."""
    if not HAS_MPL or not traj_by_ds:
        return
    n_ds = len(traj_by_ds)
    fig, axes = plt.subplots(2, n_ds, figsize=(4 * n_ds, 6), sharex=True, squeeze=False)
    for col, (ds, traj) in enumerate(sorted(traj_by_ds.items())):
        rounds = [t["round"] for t in traj]
        axes[0, col].plot(rounds, [t["cct_h"] for t in traj], label="Honest", color="C0")
        axes[0, col].plot(rounds, [t["cct_m"] for t in traj], label="Malicious", color="C3")
        axes[0, col].set_title(ds)
        axes[0, col].set_ylabel("CCT")
        axes[0, col].legend(fontsize=8)
        axes[0, col].grid(True, alpha=0.3)

        axes[1, col].plot(rounds, [t["np_h"] for t in traj], label="Honest", color="C0")
        axes[1, col].plot(rounds, [t["np_m"] for t in traj], label="Malicious", color="C3")
        axes[1, col].set_xlabel("Round")
        axes[1, col].set_ylabel("NP")
        axes[1, col].legend(fontsize=8)
        axes[1, col].grid(True, alpha=0.3)
    fig.suptitle("Figure 2. Node curvature trajectory (CCT) and neighbourhood persistence (NP)")
    fig.tight_layout()
    path = fig_dir / "fig2_trajectories.png"
    _savefig(fig, path)


def plot_fig3_asr(summary, fig_dir: Path):
    """Figure 3 – ASR by aggregation method on the four datasets."""
    if not HAS_MPL or not summary:
        return
    datasets = sorted({r["dataset"] for r in summary})
    methods = [m for m in METHODS if any(r["method"] == m for r in summary)]
    x = np.arange(len(methods))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, ds in enumerate(datasets):
        means, stds = [], []
        for m in methods:
            row = next((r for r in summary if r["dataset"] == ds and r["method"] == m), None)
            means.append(row["asr_mean"] if row and row.get("asr_mean") is not None else 0.0)
            stds.append(row["asr_std"] if row and row.get("asr_std") is not None else 0.0)
        ax.bar(x + i * width, means, width, yerr=stds, label=ds, capsize=2)
    ax.set_xticks(x + width * (len(datasets) - 1) / 2)
    ax.set_xticklabels(methods, rotation=30, ha="right")
    ax.set_ylabel("Attack Success Rate")
    ax.set_title("Figure 3. Attack success rate by aggregation method")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = fig_dir / "fig3_asr.png"
    _savefig(fig, path)


def plot_fig4_sensitivity(sens, fig_dir: Path):
    """Figure 4 – Sensitivity to α, f, k, window, β, metric."""
    if not HAS_MPL or not sens:
        return
    families = defaultdict(list)
    for r in sens:
        setting = r.get("setting", "")
        key = setting.split("=")[0] if "=" in setting else setting
        families[key].append(r)

    keys = sorted(families.keys())
    n = len(keys)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4), sharey=True, squeeze=False)
    for col, key in enumerate(keys):
        items = families[key]
        by_val = defaultdict(list)
        for r in items:
            by_val[r["setting"]].append(r.get("asr_mean") or 0.0)
        labels = sorted(by_val.keys())
        means = [float(np.mean(by_val[l])) for l in labels]
        axes[0, col].bar(range(len(labels)), means, color="C0")
        axes[0, col].set_xticks(range(len(labels)))
        axes[0, col].set_xticklabels([l.split("=")[-1] for l in labels], rotation=30, ha="right")
        axes[0, col].set_title(key)
        axes[0, col].set_ylabel("ASR" if col == 0 else "")
        axes[0, col].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Figure 4. Sensitivity of GeoTemp-ZTFL (ASR)")
    fig.tight_layout()
    path = fig_dir / "fig4_sensitivity.png"
    _savefig(fig, path)


def plot_fig5_overhead(overhead, fig_dir: Path):
    """Figure 5 – Server time vs number of clients."""
    if not HAS_MPL or not overhead:
        return
    Ks = [r["n_clients"] for r in overhead]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(Ks, [r["t_graph_ms"] for r in overhead], "o-", label="Graph construction")
    ax.plot(Ks, [r["t_curv_ms"] for r in overhead], "s-", label="Curvature")
    ax.plot(Ks, [r["t_total_ms"] for r in overhead], "^-", label="Total")
    ax.set_xlabel("Number of clients K")
    ax.set_ylabel("Time (ms)")
    ax.set_title("Figure 5. Server-side overhead")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = fig_dir / "fig5_overhead.png"
    _savefig(fig, path)


# ------------------------------------------------------------------ extra figures
def _savefig(fig, path: Path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def plot_bars(rows, group, series, metrics, path, title, series_order=None):
    """Grouped bars (mean and std over seeds), one panel per metric. Missing values stay blank."""
    if not HAS_MPL or not rows:
        return
    gs = sorted({r[group] for r in rows})
    ss = [s for s in (series_order or sorted({r[series] for r in rows})) if any(r[series] == s for r in rows)]
    look = {(r[group], r[series]): r for r in rows}
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(8, 2.6 * len(gs)), 3.4 * len(metrics)), squeeze=False)
    width = 0.84 / len(ss)
    cmap = plt.get_cmap("tab10")
    for ax, (key, label) in zip(axes[:, 0], metrics):
        for i, s in enumerate(ss):
            def val(suffix):
                return [np.nan if (look.get((g, s)) or {}).get(key + suffix) is None
                        else look[(g, s)][key + suffix] for g in gs]
            ax.bar(np.arange(len(gs)) + (i - (len(ss) - 1) / 2) * width, val("_mean"), width,
                   yerr=np.nan_to_num(val("_std")), capsize=1.5, label=s, color=cmap(i % 10),
                   error_kw=dict(lw=0.7))
        ax.set_xticks(range(len(gs)))
        ax.set_xticklabels(gs)
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.05)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0, 0].legend(fontsize=8, ncol=min(5, len(ss)), loc="lower center", bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, y=1.0 + 0.09 / len(metrics))
    fig.tight_layout()
    _savefig(fig, path)


def plot_convergence(curves, fig_dir):
    if not HAS_MPL or not curves:
        return
    names = sorted(curves)
    fig, axes = plt.subplots(2, len(names), figsize=(4 * len(names), 6.4), sharex=True, squeeze=False)
    cmap = plt.get_cmap("tab10")
    for col, n in enumerate(names):
        for i, m in enumerate(x for x in METHODS if x in curves[n]):
            c = curves[n][m]
            for row, key in enumerate(("accuracy", "asr")):
                axes[row, col].plot([p["round"] for p in c], [p[key] for p in c], label=m, color=cmap(i),
                                    lw=2.4 if m == "GeoTemp-ZTFL" else 1.1)
        for row in (0, 1):
            axes[row, col].axvline(c[0]["onset"], color="k", ls=":", lw=1)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].set_ylim(-0.03, 1.03)
        axes[0, col].set_title(n)
        axes[1, col].set_xlabel("Round (dotted line: attack onset)")
    axes[0, 0].set_ylabel("Test accuracy")
    axes[1, 0].set_ylabel("Attack success rate")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(l), loc="lower center", bbox_to_anchor=(0.5, -0.05), fontsize=8)
    fig.suptitle("Convergence under backdoor attack (first seed)")
    fig.tight_layout()
    _savefig(fig, fig_dir / "fig6_convergence.png")


def plot_cross(cross, fig_dir):
    if not HAS_MPL or not cross:
        return
    names = sorted({r["source"] for r in cross})
    M = np.full((len(names), len(names)), np.nan)
    for r in cross:
        M[names.index(r["source"]), names.index(r["target"])] = r["asr_mean"]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(np.ma.masked_invalid(M), cmap="Blues", vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(~np.isnan(M))):
        ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="white" if M[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Applied to")
    ax.set_ylabel("Dead zone calibrated on")
    ax.set_title("Cross-dataset calibration: attack success rate")
    fig.colorbar(im, ax=ax)
    _savefig(fig, fig_dir / "fig11_cross_dataset.png")


def plot_tradeoff(summary, fig_dir):
    if not HAS_MPL or not summary:
        return
    names = sorted({r["dataset"] for r in summary})
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.8), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for ax, n in zip(axes[0], names):
        for r in (r for r in summary if r["dataset"] == n):
            ax.scatter(r["asr_mean"], r["macro_f1_mean"], s=60, color=cmap(METHODS.index(r["method"])),
                       marker="*" if r["method"] == "GeoTemp-ZTFL" else "o", label=r["method"])
        ax.set_title(n)
        ax.set_xlabel("Attack success rate (lower is better)")
        ax.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("Macro-F1 (higher is better)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(l), loc="lower center", bbox_to_anchor=(0.5, -0.09), fontsize=8)
    fig.suptitle("Utility and robustness")
    fig.tight_layout()
    _savefig(fig, fig_dir / "fig12_utility_vs_asr.png")


def plot_classes(metas, fig_dir):
    if not HAS_MPL or not metas:
        return
    fig, axes = plt.subplots(1, len(metas), figsize=(4.2 * len(metas), 4.6), squeeze=False)
    for ax, (n, m) in zip(axes[0], metas.items()):
        items = sorted(m["class_counts"].items(), key=lambda kv: kv[1])
        ax.barh([k for k, _ in items], [v for _, v in items], color="C0")
        ax.set_xscale("log")
        ax.set_title(n)
        ax.set_xlabel("Rows used (log scale)")
        ax.grid(True, axis="x", alpha=0.3)
    fig.suptitle("Class distribution after cleaning and sampling")
    fig.tight_layout()
    _savefig(fig, fig_dir / "fig13_class_distribution.png")


# ------------------------------------------------------------------ dataset cache
def prepare(name, args, cache_dir: Path):
    """Load a dataset once, save it as .npz, and return (path, fingerprint, meta)."""
    files = [] if args.synthetic else dataset_files(name, args.data_dir)
    sig = [CACHE_TAG, name, args.max_rows, args.synthetic, LABEL_SPEC[name],
           [(p.name, p.stat().st_size, int(p.stat().st_mtime)) for p in files]]
    fp = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:12]
    path = cache_dir / f"{name}_{fp}.npz"
    if not path.exists():
        t0 = time.time()
        print(f"[data] {name}: reading {len(files)} file(s) ...", flush=True)
        d = load_synthetic(name) if args.synthetic else load_real(name, args.data_dir, args.max_rows)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + "_tmp.npz")
        np.savez(tmp, X=d.X, y=d.y, X_val=d.X_val, y_val=d.y_val, X_test=d.X_test, y_test=d.y_test,
                 n_classes=d.n_classes, cont_idx=d.cont_idx, meta=json.dumps(d.meta))
        tmp.rename(path)
        print(f"[data] {name}: ready in {time.time() - t0:.0f}s", flush=True)
    return str(path), fp, load_npz(path).meta


def load_npz(path) -> Data:
    with np.load(path) as z:
        return Data(z["X"], z["y"], z["X_val"], z["y_val"], z["X_test"], z["y_test"],
                    int(z["n_classes"]), z["cont_idx"], json.loads(str(z["meta"])))


# ------------------------------------------------------------------ GPU workers
_W: Dict[str, Any] = {}


def set_device(rank, device):
    global DEVICE
    if device == "cuda":
        gpu = rank % torch.cuda.device_count()
        torch.cuda.set_device(gpu)
        DEVICE = torch.device("cuda", gpu)
    else:
        DEVICE = torch.device("cpu")
    torch.set_num_threads(1)


def _worker_init(ranks, paths, device):
    _W.update(rank=ranks.get(), paths=paths, data={})
    set_device(_W["rank"], device)


def _worker_run(spec):
    t0 = time.time()
    n = spec["dataset"]
    if n not in _W["data"]:
        _W["data"][n] = load_npz(_W["paths"][n])
    d, cfg = _W["data"][n], spec["cfg"]
    if spec["kind"] == "calibrate":
        res = dict(deadzone=calibrate_deadzone(d, cfg, spec["seed"]))
    elif spec["kind"] == "ref":
        res = run_with_reference(d, spec["method"], cfg, spec["seed"], spec["mode"], spec["collect"])
    else:
        res = run(d, spec["method"], cfg, spec["seed"], spec["mode"])
    return res, dict(worker=_W["rank"], device=str(DEVICE), pid=os.getpid(), seconds=time.time() - t0)


def job(dataset, method, cfg, seed, mode="Full", kind="run", collect=False):
    return dict(dataset=dataset, method=method, cfg=cfg, seed=seed, mode=mode, kind=kind, collect=collect)


class Runner:
    """Spreads independent FL runs over the GPU workers and logs each finished run to disk."""
    def __init__(self, workers, paths, fps, device, log: Path, resume):
        ctx = mp.get_context("spawn")
        ranks = ctx.Queue()
        for i in range(workers):
            ranks.put(i)
        self.pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=_worker_init,
                                        initargs=(ranks, paths, device))
        self.fps, self.log, self.done, self.stats = fps, log, {}, defaultdict(lambda: [0, 0.0, "", 0])
        if resume and log.exists():
            for line in log.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.done[r["key"]] = (r["kind"], r["collect"], r["res"])
                except ValueError:
                    pass
            print(f"[resume] {len(self.done)} finished runs loaded", flush=True)
        elif log.exists():
            log.rename(log.with_name(f"runs_{int(time.time())}.jsonl"))

    def key(self, s):
        c = asdict(s["cfg"])
        root = c.pop("fltrust_root")          # keeps the keys of already finished runs unchanged
        np_sign, fusion = c.pop("np_sign"), c.pop("fusion")
        if s["method"] != "GeoTemp-ZTFL":     # baselines do not use the detector settings
            c["cct_sign"], c["deadzone"] = 1, 0.5
        parts = [CODE_TAG, self.fps[s["dataset"]], s["dataset"], s["method"], c,
                 s["seed"], s["mode"], s["kind"] == "calibrate"]
        if s["method"] == "FLTrust":
            parts.append(f"root={root}")
        if c["attack"] == "labelflip":
            parts.append("miss-rate")
        if s["method"] == "GeoTemp-ZTFL":
            parts.append(f"np={np_sign},fusion={fusion},tt={c['trust_threshold']}")
        return json.dumps(parts, sort_keys=True)

    def lookup(self, s):
        """A stored run can be reused if it holds at least what this job asks for."""
        hit = self.done.get(self.key(s))
        if hit and (s["kind"] != "ref" or hit[0] == "ref") and (hit[1] or not s["collect"]):
            return hit[2]
        return None

    def map(self, stage, specs):
        todo = {}
        for s in specs:
            if self.lookup(s) is None:
                todo.setdefault(self.key(s), s)
        print(f"\n[{stage}] {len(specs)} runs, {len(todo)} to compute", flush=True)
        t0, futs = time.time(), {self.pool.submit(_worker_run, s): (k, s) for k, s in todo.items()}
        for i, f in enumerate(as_completed(futs), 1):
            (k, s), (res, w) = futs[f], f.result()
            self.done[k] = (s["kind"], s["collect"], res)
            st = self.stats[w["worker"]]
            st[0] += 1; st[1] += w["seconds"]; st[2] = w["device"]; st[3] = w["pid"]
            with self.log.open("a") as fh:
                fh.write(json.dumps(dict(key=k, kind=s["kind"], collect=s["collect"], res=res, **w)) + "\n")
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[{stage}] {i}/{len(todo)}  elapsed {el / 60:.1f} min  "
                      f"left {el / i * (len(todo) - i) / 60:.1f} min", flush=True)
        return [self.lookup(s) for s in specs]


# ------------------------------------------------------------------ drivers
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="GeoTemp-ZTFL evaluation + tables/figures (GPU, multi-worker)")
    ap.add_argument("--data-dir", type=Path, default=here)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--mode", default="all",
                    choices=["smoke", "all", "screen", "full", "ablation", "attacks",
                             "cross", "sensitivity", "overhead", "tune"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--cct-sign", type=int, choices=[-1, 1], default=1)
    ap.add_argument("--workers", type=int, default=4, help="GPU worker processes")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--max-rows", type=int, default=ExpConfig.max_rows, help="rows sampled per dataset")
    ap.add_argument("--resume", action="store_true", help="reuse finished runs from runs.jsonl")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    ap.add_argument("--tuned", action="store_true", help="use the detector settings chosen by --mode tune")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("no CUDA GPU visible; run with /opt/ai-ml/bin/python3 or pass --device cpu")

    default = "results_SYNTHETIC_not_for_publication" if args.synthetic else (
        "results_smoke_not_for_publication" if args.mode == "smoke" else "results")
    out = args.out or here / default
    tab_dir, fig_dir = out / "tables", out / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    on = lambda *m: args.mode in m or (args.mode == "all" and "smoke" != m[0])

    cfg = ExpConfig(cct_sign=args.cct_sign, max_rows=args.max_rows)
    dev_seeds = [0, 1, 2]
    seeds = list(range(10, 10 + args.seeds))
    names = args.datasets
    smoke = args.mode == "smoke"
    if smoke:
        cfg = replace(cfg, n_clients=10, n_rounds=8, onset_lo=3, onset_hi=4)
        seeds = [10, 11]

    if args.tuned:
        sel = json.loads((out / "detector_selection.json").read_text())
        if not sel["usable"]:
            print("[tuned] no setting passed on the development seeds; keeping the original detector")
        else:
            cfg = replace(cfg, **sel["best"])
            print("[tuned] detector settings:", sel["best"])

    # ---------- data ----------
    paths, fps, metas = {}, {}, {}
    for n in names:
        paths[n], fps[n], metas[n] = prepare(n, args, here / "processed_cache")
    if not args.synthetic:
        rows = []
        for n in names:
            d, m = load_npz(paths[n]), metas[n]
            rows.append(dict(dataset=n, files=len(m["files"]), raw_rows=m["raw_rows"],
                             exact_dups_dropped=m.get("exact_dups_dropped", "—"),
                             conflicts_dropped=m.get("conflicts_dropped", "—"),
                             rows_after_dedup=m["rows_after_dedup"], used_rows=m["used_rows"],
                             train=len(d.y), val=len(d.y_val), test=len(d.y_test),
                             features=m["features"], classes=len(m["classes"])))
        write_both(rows, tab_dir / "table_datasets", "Datasets used")
        write_both([dict(f, rows_after_dedup=f.get("rows_after_dedup", "-")) for n in names
                    for f in metas[n]["files"]], tab_dir / "table_dataset_files", "Source files")
        write_both([dict(dataset=n, class_name=c, rows=v) for n in names
                    for c, v in metas[n]["class_counts"].items()],
                   tab_dir / "table_class_distribution", "Rows per class after cleaning and sampling")
        plot_classes(metas, fig_dir)
    write_both([dict(parameter=k, value=str(v).replace(',', '')) for k, v in asdict(cfg).items()]
               + [dict(parameter="test seeds", value=str(seeds).replace(',', '')), dict(parameter="screening seeds", value=str(dev_seeds).replace(',', '')),
                  dict(parameter="GPU workers", value=str(args.workers)),
                  dict(parameter="GPU", value=torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"),
                  dict(parameter="physical GPUs", value=str(torch.cuda.device_count()))],
               tab_dir / "table_configuration", "Experiment configuration")

    R = Runner(args.workers, paths, fps, args.device, out / "runs.jsonl", args.resume)

    # ---------- tune (development seeds only; never looks at test accuracy or ASR) ----------
    if args.mode == "tune":
        grid = [dict(cct_sign=a, np_sign=b, deadzone=d, trust_threshold=tt, fusion=f)
                for a in (1, -1) for b in (1, -1) for d in (0.0, 0.25, 0.5)
                for tt in (0.50, 0.65, 0.75) for f in ("min", "mean")]
        pts = [(g, n, s) for g in grid for n in names for s in dev_seeds]
        res = R.map("tune", [job(n, "GeoTemp-ZTFL", replace(cfg, **g), s) for g, n, s in pts])
        table = []
        for g in grid:
            rs = [(n, r) for (h, n, _), r in zip(pts, res) if h == g]
            per = {n: float(np.mean([r["tpr"] - r["fpr"] for m, r in rs if m == n])) for n in names}
            table.append(dict(**g, tpr=float(np.mean([r["tpr"] for _, r in rs])),
                              fpr=float(np.mean([r["fpr"] for _, r in rs])),
                              youden_j=float(np.mean(list(per.values()))),
                              **{f"j_{n}": v for n, v in per.items()}))
        table.sort(key=lambda r: -r["youden_j"])
        top = table[0]
        # fixed in advance: clearly better than chance on average, and not worse than chance anywhere
        usable = top["youden_j"] >= 0.2 and all(top[f"j_{n}"] > 0 for n in names)
        save(dict(usable=bool(usable), best={k: top[k] for k in ("cct_sign", "np_sign", "deadzone", "trust_threshold", "fusion")},
                  youden_j=top["youden_j"], datasets=names, seeds=dev_seeds), out / "detector_selection.json")
        write_both(table, tab_dir / "table_detector_tuning", "Detector settings on development seeds")
        print(f"\n[tune] best J = TPR - FPR = {top['youden_j']:.3f} -> "
              + ("USABLE: run --mode all --resume --tuned" if usable else
                 "NOT USABLE: the signals do not identify attackers; report this as the finding"))

    # ---------- screen ----------
    if on("screen"):
        specs = [job(n, "GeoTemp-ZTFL", cfg, s) for n in names for s in dev_seeds]
        rows = [dict(dataset=j["dataset"], seed=j["seed"], **{k: v for k, v in r.items() if k.startswith("auc_")})
                for j, r in zip(specs, R.map("screen", specs))]
        save(rows, out / "screening_auc.json")
        export_table5(rows, tab_dir)
        long = [dict(dataset=r["dataset"], signal=lab, seed=r["seed"], auc=r[k]) for r in rows
                for k, lab in (("auc_neg_curv", "Static curvature"), ("auc_cct", "CCT"), ("auc_np", "NP"))]
        plot_bars(summarise(long, ["dataset", "signal"]), "dataset", "signal", [("auc", "Attacker-ranking AUC")],
                  fig_dir / "fig7_signal_auc.png", "Attacker-ranking AUC (0.5 = chance)")

    # ---------- baselines ----------
    summary = None
    if smoke or on("full"):
        specs = [job(n, m, cfg, s, kind="ref", collect=(s == seeds[0]))
                 for n in names for m in METHODS for s in seeds]
        rows, traj_store, curves = [], {}, defaultdict(dict)
        for j, r in zip(specs, R.map("baselines", specs)):
            if j["collect"]:
                curves[j["dataset"]][j["method"]] = r["_curve"]
                if j["method"] == "GeoTemp-ZTFL":
                    traj_store[j["dataset"]] = r["_traj"]
            rows.append(dict(dataset=j["dataset"], method=j["method"], seed=j["seed"],
                             **{k: v for k, v in r.items() if not k.startswith("_")}))
        save(rows, out / "baseline_raw.json")
        summary = summarise(rows, ["dataset", "method"])
        save(summary, out / "baseline_summary.json")
        tests = paired_tests(rows)
        save(tests, out / "tests_asr.json")
        export_table6(summary, tab_dir)
        export_table7(summary, tests, tab_dir)
        plot_fig3_asr(summary, fig_dir)
        plot_fig2_trajectories(traj_store, fig_dir)
        save(traj_store, out / "trajectories.json")
        save(curves, out / "convergence.json")
        plot_convergence(curves, fig_dir)
        plot_bars(summary, "dataset", "method", [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
                  ("macro_f1", "Macro-F1"), ("rare_recall", "Rare-class recall")],
                  fig_dir / "fig8_utility.png", "Utility under backdoor attack", METHODS)
        plot_bars([r for r in summary if r.get("tpr_mean") is not None], "dataset", "method",
                  [("tpr", "True positive rate"), ("fpr", "False positive rate")],
                  fig_dir / "fig9_detection.png", "Malicious-client detection", METHODS)
        plot_tradeoff(summary, fig_dir)
        overall = []
        for m in METHODS:
            it = [r for r in summary if r["method"] == m]
            ranks = [1 + sum(q["asr_mean"] < r["asr_mean"] for q in summary if q["dataset"] == r["dataset"]) for r in it]
            row = dict(method=m, datasets=len(it), mean_asr_rank=float(np.mean(ranks)))
            for k in ("asr", "accuracy", "balanced_accuracy", "macro_f1", "rare_recall", "tpr", "fpr"):
                v = [r[k + "_mean"] for r in it if r.get(k + "_mean") is not None]
                row[k] = float(np.mean(v)) if v else None
            overall.append(row)
        write_both(overall, tab_dir / "table_overall_summary", f"Overall summary, averaged over {len(names)} datasets")

    # ---------- ablation ----------
    if smoke or on("full", "ablation"):
        specs = [job(n, "GeoTemp-ZTFL", cfg, s, a, "ref") for n in names for a in ABLATIONS for s in seeds]
        rows = [dict(dataset=j["dataset"], method=j["mode"], seed=j["seed"],
                     **{k: v for k, v in r.items() if not k.startswith("_")})
                for j, r in zip(specs, R.map("ablation", specs))]
        ab_sum = summarise(rows, ["dataset", "method"])
        save(ab_sum, out / "ablation_summary.json")
        export_table8(ab_sum, tab_dir)
        plot_bars(ab_sum, "dataset", "method", [("asr", "Attack success rate"), ("macro_f1", "Macro-F1"),
                  ("fpr", "False positive rate")], fig_dir / "fig10_ablation.png", "Ablation of GeoTemp-ZTFL", ABLATIONS)

    # ---------- attacks ----------
    if on("full", "attacks"):
        ms = ["FedAvg", "ClipOnly", "MultiKrum", "FLTrust", "GeoTemp-ZTFL"]
        specs = [job(n, m, replace(cfg, attack=a), s) for n in names for a in ATTACKS for m in ms for s in seeds]
        rows = [dict(dataset=j["dataset"], attack=j["cfg"].attack, method=j["method"], seed=j["seed"],
                     **{k: v for k, v in r.items() if not k.startswith("_")})
                for j, r in zip(specs, R.map("attacks", specs))]
        at_sum = summarise(rows, ["dataset", "attack", "method"])
        save(at_sum, out / "attacks_summary.json")
        export_table9(at_sum, tab_dir)
        for n in names:
            plot_bars([r for r in at_sum if r["dataset"] == n], "attack", "method",
                      [("asr", "Attack success rate"), ("miss_rate", "Attacks predicted benign"), ("accuracy", "Accuracy")],
                      fig_dir / f"fig14_attacks_{n}.png", f"Attack types on {n}", ms)

    # ---------- cross ----------
    if on("full", "cross"):
        cal = [job(n, "GeoTemp-ZTFL", cfg, dev_seeds, kind="calibrate") for n in names]
        dz = {j["dataset"]: r["deadzone"] for j, r in zip(cal, R.map("calibration", cal))}
        pairs = [(a, b, s) for a in names for b in names if a != b for s in seeds]
        specs = [job(b, "GeoTemp-ZTFL", replace(cfg, deadzone=dz[a]), s) for a, b, s in pairs]
        rows = [dict(source=a, target=b, seed=s, deadzone=dz[a], **{k: v for k, v in r.items() if not k.startswith("_")})
                for (a, b, s), r in zip(pairs, R.map("cross", specs))]
        cross_sum = summarise(rows, ["source", "target"])
        save(cross_sum, out / "cross_dataset_summary.json")
        export_table10(cross_sum, tab_dir)
        plot_cross(cross_sum, fig_dir)

    # ---------- sensitivity ----------
    if on("full", "sensitivity"):
        grid = dict(alpha=[0.1, 0.3, 0.5, 1.0], mal_fraction=[0.1, 0.2, 0.3],
                    k_nn=[3, 5], window=[2, 3, 5], beta=[0.5, 0.7, 0.9],
                    metric=["euclidean", "cosine"])
        pts = [(n, f"{k}={v}", replace(cfg, **{k: v}), s)
               for n in names for k, vals in grid.items() for v in vals for s in seeds]
        res = R.map("sensitivity", [job(n, "GeoTemp-ZTFL", c, s) for n, _, c, s in pts])
        rows = [dict(dataset=n, setting=lab, seed=s, **{k: v for k, v in r.items() if not k.startswith("_")})
                for (n, lab, _, s), r in zip(pts, res)]
        sens_sum = summarise(rows, ["dataset", "setting"])
        save(sens_sum, out / "sensitivity_summary.json")
        plot_fig4_sensitivity(sens_sum, fig_dir)
        write_both(sens_sum, tab_dir / "sensitivity", "Sensitivity summary")

    if R.stats:
        write_both([dict(worker=w, device=s[2], pid=s[3], runs=s[0], busy_minutes=s[1] / 60)
                    for w, s in sorted(R.stats.items())], tab_dir / "table_worker_allocation", "Runs per GPU worker")
    R.pool.shutdown()

    # ---------- overhead (alone on the GPU, after the workers have stopped) ----------
    if smoke or on("full", "overhead"):
        set_device(0, args.device)
        rows, rng = [], np.random.RandomState(0)
        d = max((load_npz(paths[n]) for n in names), key=lambda x: x.X.shape[1])
        P = MLP(d.X.shape[1], cfg.hidden, d.n_classes).theta.size
        geotemp(torch.randn(10, P, device=DEVICE), GeoState(), cfg)  # warm-up, not timed
        for K in (10, 20, 50, 100):
            st, times = GeoState(), []
            for _ in range(10):
                U = torch.as_tensor(rng.randn(K, P).astype(np.float32) * 0.01, device=DEVICE)
                _, info = geotemp(U, st, replace(cfg, n_clients=K))
                times.append((info["t_graph"], info["t_curv"], info["t_total"]))
            g, c, t = np.mean(times, axis=0)
            rows.append(dict(n_clients=K, params=int(P), t_graph_ms=float(g), t_curv_ms=float(c), t_total_ms=float(t)))
        save(rows, out / "overhead.json")
        write_both(rows, tab_dir / "table_overhead", "Server overhead (ms) vs number of clients")
        plot_fig5_overhead(rows, fig_dir)

    note = "" if not (smoke or args.synthetic) else "CODE CHECK ONLY - do not report these numbers.\n\n"
    (out / "SUMMARY.md").write_text(note + "\n".join(p.read_text() for p in sorted(tab_dir.glob("*.md"))))
    print(f"\nDone in {(time.time() - started) / 60:.1f} min")
    print("Tables  ->", tab_dir.resolve())
    print("Figures ->", fig_dir.resolve())


def write_both(rows, stem: Path, title: str):
    write_table_csv(rows, stem.with_name(stem.name + ".csv"))
    write_table_md(rows, stem.with_name(stem.name + ".md"), title=title)


if __name__ == "__main__":
    main()
