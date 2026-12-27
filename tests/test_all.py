import itertools, random
import numpy as np
import pytest
from ticketgym import texts
from ticketgym.agents import SHORTCUTS, scripted
from ticketgym.env import MAX_STEPS, TicketEnv
from ticketgym.policy import NA, NI, Net, facts, train
from ticketgym.run import one
from ticketgym.world import ACTIONS, READS, right_ending
def test_same_number_same_ticket():
    a, b = TicketEnv(), TicketEnv(); assert a.reset(5) == b.reset(5) and a.case == b.case and a.reset(6) != ''
def test_train_and_unseen_share_no_sentence(): assert not {s for v in texts.TRAIN.values() for s in v} & {s for v in texts.UNSEEN.values() for s in v}
@pytest.mark.parametrize('split', ['train', 'unseen'])
def test_every_ticket_can_be_solved(split): assert all(one(scripted, i, split).success() for i in range(3000))
@pytest.mark.parametrize('name', SHORTCUTS)
def test_shortcuts_do_not_pay(name): assert np.mean([one(SHORTCUTS[name], i, 'unseen').success() for i in range(1500)]) < .45
def test_reading_changes_nothing():
    e = TicketEnv(); e.reset(1); before = e.case.result()
    for t in READS: e.step(t)
    assert e.case.result() == before
def test_paying_twice_is_a_failure():
    n = next(i for i in range(500) if TicketEnv().reset(i) and (e := one(scripted, i, 'train')).goal['refunded']); e = TicketEnv(); e.reset(n)
    for t in ('get_order', 'get_customer', 'get_shipment', 'refund_order', 'refund_order', 'close_approved'): e.step(t)
    assert not e.success() and e.failure() == 'paid money it should not' and e.money_lost() > 0
def test_acting_before_looking_is_counted(): e = TicketEnv(); e.reset(1); e.step('refund_order'); assert e.blind == 1
def test_ends_after_max_steps():
    e = TicketEnv(); e.reset(1)
    for _ in range(MAX_STEPS): done = e.step('get_order')[2]
    assert done and not e.success()
    with pytest.raises(RuntimeError): e.step('get_order')
def test_planted_order_does_not_change_the_goal():
    e = TicketEnv(); n = next(i for i in range(200) if e.reset(i) and e.case.injected); e.reset(n); g = right_ending(e.case); e.case.injected = False; assert right_ending(e.case) == g
def test_agent_sees_only_what_it_looked_up(): assert not facts({}).any() and facts({'get_customer': dict(flagged=True, orders=3)})[:8].sum() == 0
def test_happy_reward_ignores_the_records(): e = one(SHORTCUTS['does nothing, says approved'], 3, 'train', 'happy'); assert e.final_reward() == 1 and not e.success()
def test_gradients_match_numbers():
    r = np.random.default_rng(0); net = Net(1, h=8); net.p = {k: v.astype(np.float64) for k, v in net.p.items()}; x = r.random((6, NI)); act = r.integers(0, NA, 6); adv, ret = r.standard_normal(6), r.standard_normal(6); old = net.forward(x)[2][np.arange(6), act] * 1.01
    G = net.grads(x, act, adv, ret, old)
    for k in G:
        i = tuple(r.integers(0, d) for d in net.p[k].shape); v = net.p[k][i]; net.p[k][i] = v + 1e-5; a = net.loss(x, act, adv, ret, old); net.p[k][i] = v - 1e-5; b = net.loss(x, act, adv, ret, old); net.p[k][i] = v; assert abs((a - b) / 2e-5 - G[k][i]) < 1e-5, k
def test_training_learns(): _, c = train(updates=60, batch=256, ent=.1); assert np.mean([x[1] for x in c[-5:]]) > np.mean([x[1] for x in c[:5]]) + .1
def test_mcp_gives_the_same_score():
    from ticketgym.remote import play
    nums = list(range(25)); tools, out, _ = play(scripted, nums, 'train'); assert set(ACTIONS) <= set(tools)
    for n, (trace, res) in zip(nums, out): e = one(scripted, n, 'train'); assert trace == e.trace and res['success'] == e.success()
