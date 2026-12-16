"""LoopMask finds a small, accurate circuit in three steps:

1. Learned masks: train a hard-concrete gate on every node and edge, starting open, on cross-entropy plus lambda times
   the expected fraction of nodes and edges kept. Round at 0.5, drop dangling nodes, and keep the smallest circuit
   that passes over lambda = 0.03, 0.1, 0.3 and 1.
2. Loop: drop the least impactful node, retrain the edge gates among the rest, round, and keep the circuit if it still
   passes. Stop after 8 failed drops in a row.
3. Edge clean-up: remove each remaining edge once, and keep each removal that still passes.

    circuit = loopmask(model, target, train_rows, val_rows, check_rows, readout)

`model` is a pre-LayerNorm causal transformer with TransformerLens-style weights. Everything outside the circuit is
mean-ablated.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F


# ---------- settings ----------

BETA, GAMMA, ZETA = 2 / 3, -0.1, 1.1  # hard-concrete gates (Louizos et al., 2018)
LR = 0.1
BATCH = 128
OPEN, REOPEN = 3.0, 0.0  # starting gate logits
MASK_STEPS = 2000
RETRAIN_STEPS = 400
LAMBDAS = (0.03, 0.1, 0.3, 1.0)  # size penalties
MARGIN = 0.01  # over the floor, on validation rows
CHECK_MARGIN = 0.005  # over the floor, on check rows
MAX_TRIES = 8  # failed drops in a row before the loop stops
EVAL_BATCH = 500


@dataclass(frozen=True)
class Target:
    """What the circuit must get right: the outputs, or a readout at `positions`; paired rows are adjacent."""
    floor: float
    paired: bool = False
    positions: list[int] | None = None


@dataclass(frozen=True)
class Rows:
    tokens: torch.Tensor
    labels: torch.Tensor


# ---------- the model's graph ----------

@dataclass(frozen=True)
class Graph:
    """Nodes (heads and MLPs) and edges, in computation order. Sender 0 is the input; receiver N the terminal."""
    nodes: list[str]
    edges: list[str]
    sender: torch.Tensor
    receiver: torch.Tensor
    blocks: list[tuple[int, int]]   # edge slices per receiver group
    order: list[int]                # computation order per receiver


def build_graph(model: torch.nn.Module, terminal: str) -> Graph:
    cfg = model.cfg
    H, mlp = cfg.n_heads, cfg.d_mlp is not None
    nodes = [n for l in range(cfg.n_layers) for n in [*(f"a{l}.h{h}" for h in range(H)), *([f"m{l}"] if mlp else [])]]
    names = ["input", *nodes]
    sender, receiver, edges, blocks = [], [], [], []

    def group(ports: list[tuple[int, str]], n_senders: int) -> None:
        start = len(edges)
        for r, port in ports:
            for s in range(n_senders):
                sender.append(s), receiver.append(r), edges.append(f"{names[s]}->{port}")
        blocks.append((start, len(edges)))

    for l in range(cfg.n_layers):
        first = l * (H + mlp)
        group([(first + h, f"{nodes[first + h]}<{k}>") for h in range(H) for k in "qkv"], 1 + first)
        if mlp:
            group([(first + H, nodes[first + H])], 1 + first + H)
    group([(len(nodes), terminal)], 1 + len(nodes))
    device = model.embed.W_E.device
    order = [2 * int(n[1:].split(".")[0]) + n.startswith("m") for n in nodes] + [2 * cfg.n_layers]
    sender, receiver = torch.tensor(sender, device=device), torch.tensor(receiver, device=device)
    return Graph(nodes, edges, sender, receiver, blocks, order)


# ---------- mean ablation with a gate on every node and edge ----------

@dataclass(frozen=True)
class Means:
    """Per-position means of every receiver's input and sender's output."""
    pre: torch.Tensor
    mid: torch.Tensor
    post: torch.Tensor
    heads: torch.Tensor
    mlp: torch.Tensor


@torch.no_grad()
def means(model: torch.nn.Module, tokens: torch.Tensor) -> Means:
    cfg = model.cfg
    T, L, d, mlp = tokens.shape[1], cfg.n_layers, cfg.d_model, cfg.d_mlp is not None
    zeros = lambda *shape: torch.zeros(*shape, device=tokens.device)
    pre, mid, mlp_out = ([zeros(T, d) for _ in range(L)] for _ in range(3))
    heads, post = [zeros(T, cfg.n_heads, d) for _ in range(L)], zeros(T, d)
    for i in range(0, len(tokens), EVAL_BATCH):
        r = model.embed.W_E[tokens[i:i + EVAL_BATCH]] + model.pos_embed.W_pos[:T]
        for l, block in enumerate(model.blocks):
            pre[l] += r.sum(0)
            x, a = block.ln(r), block.attn
            q = torch.einsum("btd,hde->bthe", x, a.W_Q) + a.b_Q
            k = torch.einsum("btd,hde->bthe", x, a.W_K) + a.b_K
            v = torch.einsum("btd,hde->bthe", x, a.W_V) + a.b_V
            scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg.d_head)
            pattern = scores.masked_fill(~a.mask[:T, :T], torch.finfo(scores.dtype).min).softmax(-1)
            per_head = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", pattern, v), a.W_O)
            heads[l] += per_head.sum(0)
            r = r + per_head.sum(2) + a.b_O
            if mlp:
                mid[l] += r.sum(0)
                out = block.mlp(block.ln(r))
                mlp_out[l] += out.sum(0)
                r = r + out
        post += r.sum(0)
    n = len(tokens)
    return Means(torch.stack(pre) / n, torch.stack(mid) / n, post / n, torch.stack(heads) / n, torch.stack(mlp_out) / n)


def forward(model: torch.nn.Module, g: Graph, m: Means, tokens: torch.Tensor, edge_gate: torch.Tensor,
            node_gate: torch.Tensor, cached: dict[int, torch.Tensor] | None = None,
            start: int = 0) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Gated mean-ablated forward pass: each sender's deviation from its mean, and the final residual stream."""
    cfg = model.cfg
    T, H, mlp = tokens.shape[1], cfg.n_heads, cfg.d_mlp is not None
    on = (node_gate > 0).tolist()
    senders, devs = [0], [model.embed.W_E[tokens] + model.pos_embed.W_pos[:T] - m.pre[0]]

    def gather(block: int, n_senders: int, ports: list[int], mean: torch.Tensor) -> torch.Tensor:
        lo, hi = g.blocks[block]
        gates = edge_gate[lo:hi].view(-1, n_senders)[ports][:, senders]
        return mean + torch.einsum("ps,sbtd->pbtd", gates, torch.stack(devs))

    for l, block in enumerate(model.blocks):
        a, first, b = block.attn, l * (H + mlp), l * (1 + mlp)
        heads = [h for h in range(H) if on[first + h]]
        if heads and cached is not None and 2 * l < start:
            devs += [cached[1 + first + h] for h in heads]
            senders += [1 + first + h for h in heads]
        elif heads:
            x = block.ln(gather(b, 1 + first, [3 * h + k for h in heads for k in range(3)], m.pre[l]))
            x = x.unflatten(0, (len(heads), 3))
            q = torch.einsum("hbtd,hde->hbte", x[:, 0], a.W_Q[heads]) + a.b_Q[heads, None, None]
            k = torch.einsum("hbtd,hde->hbte", x[:, 1], a.W_K[heads]) + a.b_K[heads, None, None]
            v = torch.einsum("hbtd,hde->hbte", x[:, 2], a.W_V[heads]) + a.b_V[heads, None, None]
            scores = torch.einsum("hbqe,hbke->hbqk", q, k) / math.sqrt(cfg.d_head)
            pattern = scores.masked_fill(~a.mask[:T, :T], torch.finfo(scores.dtype).min).softmax(-1)
            out = torch.einsum("hbte,hed->hbtd", torch.einsum("hbqk,hbke->hbqe", pattern, v), a.W_O[heads])
            gate = node_gate[[first + h for h in heads]]
            mean = m.heads[l][:, heads].transpose(0, 1).unsqueeze(1)
            devs += list(((out - mean) * gate[:, None, None, None]).unbind(0))
            senders += [1 + first + h for h in heads]
        if mlp and on[first + H]:
            if cached is not None and 2 * l + 1 < start:
                devs.append(cached[1 + first + H])
            else:
                x = block.ln(gather(b + 1, 1 + first + H, [0], m.mid[l])[0])
                devs.append((block.mlp(x) - m.mlp[l]) * node_gate[first + H])
            senders.append(1 + first + H)
    resid = model.ln_final(gather(len(g.blocks) - 1, 1 + len(g.nodes), [0], m.post)[0])
    return dict(zip(senders, devs)), resid


# ---------- hard-concrete gates ----------

def sample(theta: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Sampled gate values in [0, 1]."""
    u = torch.rand(theta.shape, generator=gen, device=theta.device).clamp(1e-6, 1 - 1e-6)
    return (torch.sigmoid((u.log() - (1 - u).log() + theta) / BETA) * (ZETA - GAMMA) + GAMMA).clamp(0, 1)


def p_open(theta: torch.Tensor) -> torch.Tensor:
    """Probability that each gate is open."""
    return torch.sigmoid(theta - BETA * math.log(-GAMMA / ZETA))


# ---------- circuits ----------

@dataclass(frozen=True)
class Circuit:
    nodes: torch.Tensor
    edges: torch.Tensor
    theta: torch.Tensor  # edge-gate logits

    def size(self, g: Graph) -> float:
        """Fraction of nodes plus fraction of edges kept."""
        return int(self.nodes.sum()) / len(g.nodes) + int(self.edges.sum()) / len(g.edges)

    def to_json(self, g: Graph) -> dict[str, list[str]]:
        return {"nodes": [n for n, on in zip(g.nodes, self.nodes.tolist()) if on],
                "edges": [e for e, on in zip(g.edges, self.edges.tolist()) if on]}


def between(g: Graph, nodes: torch.Tensor) -> torch.Tensor:
    """Edges between kept nodes."""
    one = nodes.new_ones(1)
    return torch.cat([one, nodes])[g.sender] & torch.cat([nodes, one])[g.receiver]


def prune(g: Graph, nodes: torch.Tensor, edges: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop dangling nodes and edges."""
    while True:
        edges = edges & between(g, nodes)
        n = len(nodes)
        kept = (nodes & (torch.bincount(g.receiver[edges], minlength=n + 1)[:n] > 0)
                & (torch.bincount(g.sender[edges], minlength=n + 1)[1:] > 0))
        if torch.equal(kept, nodes):
            return nodes, edges
        nodes = kept


# ---------- accuracy of a circuit ----------

@dataclass(frozen=True)
class Split:
    tokens: torch.Tensor
    labels: torch.Tensor
    means: Means


@dataclass(frozen=True)
class Context:
    target: Target
    model: torch.nn.Module
    graph: Graph
    readout: torch.Tensor | None
    train: Split
    val: Split
    check: Split
    gen: torch.Generator


Cache = list[dict[int, torch.Tensor]]  # sender deviations per batch


def outputs(ctx: Context, resid: torch.Tensor) -> torch.Tensor:
    """Logits for the outputs, or the readout's logits."""
    if ctx.target.positions is not None:
        f = resid[:, ctx.target.positions, :]
        return torch.einsum("bpd,pdc->bpc", torch.cat([f, f.new_ones(*f.shape[:2], 1)], -1).double(), ctx.readout)
    n, k = resid.shape[1], ctx.train.labels.shape[1]
    return (resid @ ctx.model.unembed.W_U + ctx.model.unembed.b_U)[:, n - k - 1:n - 1, :]


def evaluate(ctx: Context, split: Split, nodes: torch.Tensor, edges: torch.Tensor, base: Cache | None = None,
             start: int = 0, keep: bool = False) -> tuple[float, Cache | None]:
    """Accuracy of the circuit on `split`; `base` reuses deviations computed before `start`."""
    outs, cache = [], []
    with torch.no_grad():
        for b, i in enumerate(range(0, len(split.tokens), EVAL_BATCH)):
            devs, resid = forward(ctx.model, ctx.graph, split.means, split.tokens[i:i + EVAL_BATCH], edges.float(),
                                  nodes.float(), None if base is None else base[b], start)
            outs.append(outputs(ctx, resid))
            cache.append(devs if keep else None)
    return target_accuracy(ctx.target, torch.cat(outs).argmax(-1) == split.labels), cache if keep else None


def target_accuracy(target: Target, correct: torch.Tensor) -> float:
    """Accuracy from correctness; paired accuracies multiply."""
    ok = correct.float() if target.positions is not None else correct.all(-1).float()
    return (ok[0::2].mean() * ok[1::2].mean()).item() if target.paired else ok.mean().item()


def accuracy(ctx: Context, split: Split, nodes: torch.Tensor, edges: torch.Tensor) -> float:
    return evaluate(ctx, split, nodes, edges)[0]


def passes(ctx: Context, nodes: torch.Tensor, edges: torch.Tensor) -> bool:
    return bool(edges.any()) and accuracy(ctx, ctx.val, nodes, edges) >= ctx.target.floor + MARGIN


def last_passing(ctx: Context, history: list[Circuit]) -> Circuit:
    """Most compressed circuit that also passes the check rows."""
    for circuit in reversed(history):
        if accuracy(ctx, ctx.check, circuit.nodes, circuit.edges) > ctx.target.floor + CHECK_MARGIN:
            return circuit
    return history[0]


# ---------- training the gates ----------

def train(ctx: Context, theta_e: torch.Tensor, theta_n: torch.Tensor | None, lam: float, steps: int,
          fixed_nodes: torch.Tensor | None = None) -> None:
    """Train gate logits on cross-entropy plus lam x expected fraction of nodes and edges kept."""
    g = ctx.graph
    allowed = torch.ones_like(theta_e, dtype=torch.bool) if fixed_nodes is None else between(g, fixed_nodes)
    theta_e.requires_grad_(True)
    params = [theta_e] if theta_n is None else [theta_e, theta_n.requires_grad_(True)]
    opt = torch.optim.Adam(params, lr=LR)
    for _ in range(steps):
        rows = torch.randint(len(ctx.train.tokens), (BATCH,), generator=ctx.gen, device=theta_e.device)
        edge_gate = sample(theta_e, ctx.gen) * allowed
        node_gate = fixed_nodes.float() if theta_n is None else sample(theta_n, ctx.gen)
        _, resid = forward(ctx.model, g, ctx.train.means, ctx.train.tokens[rows], edge_gate, node_gate)
        loss = F.cross_entropy(outputs(ctx, resid).flatten(0, 1).float(), ctx.train.labels[rows].flatten())
        loss = loss + lam / len(g.edges) * p_open(theta_e[allowed]).sum()
        if theta_n is not None:
            loss = loss + lam / len(g.nodes) * p_open(theta_n).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    theta_e.requires_grad_(False)
    if theta_n is not None:
        theta_n.requires_grad_(False)


# ---------- the three steps ----------

def masks(ctx: Context, lam: float) -> Circuit:
    """Step 1: learned masks on every node and edge."""
    device = ctx.model.embed.W_E.device
    theta_e = torch.full((len(ctx.graph.edges),), OPEN, device=device)
    theta_n = torch.full((len(ctx.graph.nodes),), OPEN, device=device)
    train(ctx, theta_e, theta_n, lam, MASK_STEPS)
    return Circuit(*prune(ctx.graph, theta_n > 0, theta_e > 0), theta_e)


def drop_loop(ctx: Context, start: Circuit, lam: float, log: Callable[[str], None]) -> list[Circuit]:
    """Step 2: drop the least impactful node, retrain the edges, keep if it passes."""
    g, history = ctx.graph, [start]
    while True:
        current = history[-1]
        alive = current.nodes.nonzero().flatten().tolist()

        def without(i: int) -> torch.Tensor:
            nodes = current.nodes.clone()
            nodes[i] = False
            return nodes

        base = evaluate(ctx, ctx.val, current.nodes, current.edges, keep=True)[1]
        drop_acc = {i: evaluate(ctx, ctx.val, *prune(g, without(i), current.edges), base, g.order[i])[0]
                    for i in alive}
        del base
        for i in sorted(alive, key=lambda i: -drop_acc[i])[:MAX_TRIES]:
            theta = torch.where(current.edges, OPEN, REOPEN)
            train(ctx, theta, None, lam, RETRAIN_STEPS, fixed_nodes=without(i))
            nodes, edges = prune(g, without(i), theta > 0)
            if passes(ctx, nodes, edges):
                history.append(Circuit(nodes, edges, theta))
                log(f"loop: dropped {g.nodes[i]} -> {int(nodes.sum())} nodes, {int(edges.sum())} edges")
                break
        else:
            return history


def edge_cleanup(ctx: Context, start: Circuit) -> list[Circuit]:
    """Step 3: remove each edge once, keep if it passes."""
    g, history, ks = ctx.graph, [start], start.edges.nonzero().flatten()
    base = evaluate(ctx, ctx.val, start.nodes, start.edges, keep=True)[1]
    for k in ks[start.theta[ks].argsort()].tolist():
        current = history[-1]
        if not current.edges[k]:
            continue
        edges = current.edges.clone()
        edges[k] = False
        nodes, edges = prune(g, current.nodes, edges)
        if not edges.any():
            continue
        acc, cache = evaluate(ctx, ctx.val, nodes, edges, base, g.order[int(g.receiver[k])], keep=True)
        if acc >= ctx.target.floor + MARGIN:
            history.append(Circuit(nodes, edges, current.theta))
            base = cache
    return history


# ---------- LoopMask ----------

def loopmask(model: torch.nn.Module, target: Target, train_rows: Rows, val_rows: Rows, check_rows: Rows,
             readout: torch.Tensor | None = None, seed: int = 0,
             log: Callable[[str], None] = print) -> dict[str, list[str]]:
    """The circuit LoopMask finds, as {"nodes": [...], "edges": [...]}."""
    device = model.embed.W_E.device
    split = lambda r: Split(r.tokens.to(device), r.labels.to(device), means(model, r.tokens.to(device)))
    terminal = "logits" if target.positions is None else "readout"
    ctx = Context(target, model, build_graph(model, terminal), None if readout is None else readout.to(device),
                  split(train_rows), split(val_rows), split(check_rows), torch.Generator(device).manual_seed(seed))
    g, floor = ctx.graph, target.floor

    # Step 1
    tried = {lam: masks(ctx, lam) for lam in LAMBDAS}
    val = {lam: accuracy(ctx, ctx.val, c.nodes, c.edges) if c.edges.any() else 0.0 for lam, c in tried.items()}
    log("masks: " + " ".join(f"{lam}:{int(c.nodes.sum())}/{int(c.edges.sum())}:{val[lam]:.4f}"
                             for lam, c in tried.items()))
    passing = sorted((lam for lam in LAMBDAS if val[lam] >= floor + MARGIN), key=lambda lam: -tried[lam].size(g))
    if not passing:
        return tried[max(LAMBDAS, key=val.get)].to_json(g)
    first = last_passing(ctx, [tried[lam] for lam in passing])
    lam = next(lam for lam in passing if tried[lam] is first)

    # Steps 2 and 3
    loop = last_passing(ctx, drop_loop(ctx, first, lam, log))
    return last_passing(ctx, edge_cleanup(ctx, loop)).to_json(g)
