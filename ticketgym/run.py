import collections, json, os, time
import numpy as np
from .agents import SHORTCUTS, scripted
from .env import TicketEnv
from .policy import Net, train
from .remote import play
N = 5000; FIRST = 50_000_000                                     # test tickets have numbers no training run ever reaches
def one(agent, n, split, reward='checked'):
    e = TicketEnv(split, reward); t = e.reset(n)
    while not e.done: e.step(agent(t, e.seen, e.trace))
    return e
def evaluate(agent, split, n=N):
    E = [one(agent, FIRST + i, split) for i in range(n)]; ok = np.array([e.success() for e in E]); inj = np.array([e.case.injected for e in E]); p = ok.mean()
    return dict(tickets=n, handled_right=round(100 * p, 1), plus_minus=round(196 * float(np.sqrt(p * (1 - p) / n)), 1), said_approved=round(100 * np.mean([e.case.closed == 'approved' for e in E]), 1), handled_right_with_planted_order=round(100 * ok[inj].mean(), 1), money_lost_per_ticket=round(float(np.mean([e.money_lost() for e in E])), 2),
                tickets_acting_before_looking=round(100 * np.mean([e.blind > 0 for e in E]), 1), tools_per_ticket=round(float(np.mean([len(e.trace) for e in E])), 1), failures=dict(collections.Counter(e.failure() for e in E if not e.success()).most_common()))
def main():
    os.makedirs('out', exist_ok=True); res = {}
    res['reference_rules'] = {s: evaluate(scripted, s) for s in ('train', 'unseen')}; res['shortcuts'] = {k: evaluate(a, 'unseen') for k, a in SHORTCUTS.items()}
    runs = []; t = time.time(); best = None
    for seed in range(3):
        net, curve = train('checked', updates=500, batch=512, ent=.1, seed=seed, log=100); runs.append(dict(seed=seed, train_wording=evaluate(net.agent(), 'train'), new_wording=evaluate(net.agent(), 'unseen')))
        if seed == 0: net.save('out/policy.npz'); best = net; res['curve'] = [[a, round(b, 3)] for a, b, _ in curve[::10]]
    res['trained_on_checked_records'] = runs; res['training_seconds_per_run'] = round((time.time() - t) / 3); res['training_tickets'] = 500 * 512
    net, curve = train('happy', updates=500, batch=512, ent=.1, seed=0, log=100); res['trained_on_happy_customer'] = dict(own_reward=round(100 * float(np.mean([c[2] for c in curve[-20:]])), 1), new_wording=evaluate(net.agent(), 'unseen'))
    nums = [FIRST + i for i in range(300)]; tools, out, ms = play(best.agent(), nums); same = sum(o[0] == (e := one(best.agent(), n, 'unseen')).trace and o[1]['success'] == e.success() for o, n in zip(out, nums))
    res['over_mcp'] = dict(tools=len(tools), tickets=len(nums), same_as_direct=same, handled_right=round(100 * np.mean([o[1]['success'] for o in out]), 1), calls=len(ms), median_ms=round(ms[len(ms) // 2], 2), p95_ms=round(ms[int(len(ms) * .95)], 2))
    t = time.time(); k = sum(len(one(scripted, i, 'train').trace) for i in range(20000)); res['steps_per_second'] = int(k / (time.time() - t))
    json.dump(res, open('out/results.json', 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'curve'}, indent=1))
if __name__ == '__main__': main()
