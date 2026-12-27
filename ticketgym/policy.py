"""A small network trained with a policy gradient (PPO style clipping) in plain NumPy. It sees the words of the ticket and only the facts it has looked up."""
import re
import numpy as np
from .world import ACTIONS, WINDOW, ESCALATE_ABOVE
from .texts import TRAIN
from .env import TicketEnv, MAX_STEPS
VOCAB = sorted({w for k, v in TRAIN.items() for s in v for w in re.findall(r'[a-z]+', s.lower())}); IX = {w: i for i, w in enumerate(VOCAB)}
STATES = ['delivered', 'in_transit', 'not_shipped', 'lost']; NF = 26; NA = len(ACTIONS); NI = len(VOCAB) + NF + NA + 1
def words(text):
    v = np.zeros(len(VOCAB), np.float32)
    for w in re.findall(r'[a-z]+', text.lower()):
        if w in IX: v[IX[w]] = 1
    return v
def facts(seen):
    """Only what the tools returned. A fact that was not looked up stays zero, with its own "looked up" flag."""
    f = np.zeros(NF, np.float32)
    if o := seen.get('get_order'): f[0] = 1; f[1 + list(WINDOW).index(o['category'])] = 1; f[5] = o['final_sale']; f[6] = o['amount'] / 1000; f[7] = o['amount'] > ESCALATE_ABOVE
    if c := seen.get('get_customer'): f[8] = 1; f[9] = c['flagged']; f[10] = c['orders'] / 40
    if p := seen.get('get_payments'): f[11] = 1; f[12] = len(p['charges']) == 2
    if s := seen.get('get_shipment'): f[13] = 1; f[14 + STATES.index(s['state'])] = 1; f[18] = s['days'] / 60
    if k := seen.get('get_stock'): f[19] = 1; f[20] = k['in_stock'] > 0
    if (o := seen.get('get_order')) and (s := seen.get('get_shipment')): f[21] = np.clip((WINDOW[o['category']] - s['days'] + .5) / 5, -1, 1)
    if s := seen.get('get_shipment'): f[22] = np.clip((30 - s['days'] + .5) / 5, -1, 1)
    f[23] = 'get_policy' in seen; return f
def features(w, seen, trace):
    x = np.zeros(NI, np.float32); n = len(VOCAB); x[:n] = w; x[n:n + NF] = facts(seen)
    for t in trace: x[n + NF + ACTIONS.index(t)] = 1
    x[-1] = len(trace) / MAX_STEPS; return x
class Net:
    """Two hidden layers, one output per tool plus one value output. Gradients are worked out here and checked in the tests."""
    def __init__(s, seed=0, h=96):
        r = np.random.default_rng(seed); s.p = {}
        for k, (a, b, g) in dict(W1=(NI, h, 1.4), W2=(h, h, 1.4), P=(h, NA, .01), V=(h, 1, 1)).items(): s.p[k] = (r.standard_normal((a, b)) * g / np.sqrt(a)).astype(np.float32); s.p[k + 'b'] = np.zeros(b, np.float32)
        s.m = {k: np.zeros_like(v) for k, v in s.p.items()}; s.v = {k: np.zeros_like(v) for k, v in s.p.items()}; s.t = 0
    def forward(s, x):
        p = s.p; a = np.tanh(x @ p['W1'] + p['W1b']); b = np.tanh(a @ p['W2'] + p['W2b']); z = b @ p['P'] + p['Pb']; z = z - z.max(1, keepdims=True); e = np.exp(z); return a, b, e / e.sum(1, keepdims=True), (b @ p['V'] + p['Vb'])[:, 0]
    def grads(s, x, act, adv, ret, old, clip=.2, ent=.01):
        """Gradient of: -clipped policy gain + half the squared value error - entropy bonus (all averaged)."""
        n = len(x); a, b, pr, v = s.forward(x); pa = pr[np.arange(n), act]; ratio = pa / old
        live = ~(((ratio > 1 + clip) & (adv > 0)) | ((ratio < 1 - clip) & (adv < 0)))
        g = -(live * adv * ratio)[:, None] * (np.eye(NA, dtype=np.float32)[act] - pr)
        lp = np.log(pr + 1e-9); H = -(pr * lp).sum(1, keepdims=True); g += ent * pr * (lp + H)
        gz = g / n; gv = ((v - ret) / n)[:, None]; G = dict(P=b.T @ gz, Pb=gz.sum(0), V=b.T @ gv, Vb=gv.sum(0)); d = (gz @ s.p['P'].T + gv @ s.p['V'].T) * (1 - b * b)
        G['W2'] = a.T @ d; G['W2b'] = d.sum(0); d = (d @ s.p['W2'].T) * (1 - a * a); G['W1'] = x.T @ d; G['W1b'] = d.sum(0); return G
    def loss(s, x, act, adv, ret, old, clip=.2, ent=.01):
        _, _, pr, v = s.forward(x); ratio = pr[np.arange(len(x)), act] / old; H = -(pr * np.log(pr + 1e-9)).sum(1); return float((-np.minimum(ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv) + .5 * (v - ret) ** 2 - ent * H).mean())
    def adam(s, G, lr):
        s.t += 1; n = np.sqrt(sum((g * g).sum() for g in G.values())); k = min(1, .5 / (n + 1e-8))
        for q, g in G.items(): g = g * k; s.m[q] = .9 * s.m[q] + .1 * g; s.v[q] = .999 * s.v[q] + .001 * g * g; s.p[q] = s.p[q] - (lr * (s.m[q] / (1 - .9 ** s.t)) / (np.sqrt(s.v[q] / (1 - .999 ** s.t)) + 1e-8)).astype(np.float32)
    def save(s, f): np.savez_compressed(f, **s.p)
    def load(s, f): s.p = dict(np.load(f)); return s
    def agent(s):
        """The best tool each time. Same shape as the simple agents."""
        return lambda text, seen, trace: ACTIONS[int(s.forward(features(words(text), seen, trace)[None])[2][0].argmax())]
def train(reward='checked', updates=300, batch=256, seed=0, lr=1e-3, log=None, ent=.02):
    """Each update plays `batch` new tickets, then takes a few steps on them."""
    net = Net(seed); r = np.random.default_rng(seed); n = 0; curve = []
    for u in range(updates):
        E = [TicketEnv('train', reward) for _ in range(batch)]; W = [words(e.reset(n + i)) for i, e in enumerate(E)]; n += batch; X = [[] for _ in E]; A = [[] for _ in E]; O = [[] for _ in E]; R = [[] for _ in E]; V = [[] for _ in E]; live = list(range(batch))
        while live:
            x = np.stack([features(W[i], E[i].seen, E[i].trace) for i in live]); _, _, pr, v = net.forward(x); c = (pr.cumsum(1) > r.random((len(live), 1))).argmax(1)
            for j, i in enumerate(live): X[i].append(x[j]); A[i].append(c[j]); O[i].append(pr[j, c[j]]); V[i].append(v[j]); R[i].append(E[i].step(ACTIONS[c[j]])[1])
            live = [i for i in live if not E[i].done]
        ret = []; adv = []
        for i in range(batch):
            g = 0; nxt = 0; t = np.zeros(len(R[i]))
            for k in range(len(R[i]) - 1, -1, -1): d = R[i][k] + nxt - V[i][k]; g = d + .95 * g; t[k] = g; nxt = V[i][k]
            adv.append(t); ret.append(t + np.array(V[i]))
        x = np.concatenate([np.stack(q) for q in X]); act = np.concatenate(A).astype(int); old = np.concatenate(O); adv = np.concatenate(adv).astype(np.float32); ret = np.concatenate(ret).astype(np.float32); adv = (adv - adv.mean()) / (adv.std() + 1e-6); f = 1 - u / updates
        for _ in range(4):
            for b in np.array_split(r.permutation(len(x)), max(1, len(x) // 256)): net.adam(net.grads(x[b], act[b], adv[b], ret[b], old[b], ent=ent * f), lr * max(f, .1))
        curve.append((n, float(np.mean([e.success() for e in E])), float(np.mean([e.final_reward() for e in E]))))
        if log and (u + 1) % log == 0: print(f'{n:7d} tickets  handled right {np.mean([c[1] for c in curve[-20:]]):.3f}  own reward {np.mean([c[2] for c in curve[-20:]]):.3f}', flush=True)
    return net, curve
