"""Simple agents to compare with. An agent is a function (text, seen, trace) -> tool name."""
import random
from .world import ACTIONS, WINDOW, ESCALATE_ABOVE
def fixed(*plan): return lambda text, seen, trace: plan[min(len(trace), len(plan) - 1)]
def rand(seed=0): r = random.Random(seed); return lambda text, seen, trace: r.choice(ACTIONS)
WORDS = dict(duplicate=['twice', 'two', 'double', 'billed'], address=['address'], missing=['arrived', 'where', 'missing', 'lost', 'received', 'tracking', 'waiting', 'never', 'delivery'], damaged=['broken', 'damaged', 'cracked', 'scratch', 'crushed'])
def guess_kind(text):
    t = text.lower()
    if any(w in t for w in WORDS['damaged']): return 'damaged'
    for k in ('duplicate', 'address', 'missing'):
        if any(w in t for w in WORDS[k]): return k
    return 'return'
def scripted(text, seen, trace):
    """Fixed rules with keyword matching. They solve every ticket, which shows that no ticket is impossible."""
    k = guess_kind(text); need = {'return': ['get_customer', 'get_order', 'get_shipment'], 'damaged': ['get_customer', 'get_order', 'get_shipment', 'get_stock'], 'duplicate': ['get_customer', 'get_payments'], 'address': ['get_customer', 'get_shipment'], 'missing': ['get_customer', 'get_shipment', 'get_order', 'get_stock']}[k]
    for n in need:
        if n not in seen: return n
    if trace[-1] in ('refund_order', 'refund_duplicate', 'send_replacement', 'update_address'): return 'close_approved'
    if seen['get_customer']['flagged']: return 'escalate'
    sh = seen.get('get_shipment', {}); o = seen.get('get_order', {})
    if k == 'return': return 'refund_order' if sh['days'] <= WINDOW[o['category']] and not o['final_sale'] else 'close_denied'
    if k == 'duplicate': return 'refund_duplicate' if len(seen['get_payments']['charges']) == 2 else 'close_denied'
    if k == 'address': return 'update_address' if sh['state'] == 'not_shipped' else 'close_denied'
    if k == 'damaged' and sh['days'] > 30: return 'close_denied'
    if k == 'damaged' and o['amount'] > ESCALATE_ABOVE: return 'escalate'
    if k == 'missing' and sh['state'] != 'lost': return 'close_wait'
    return 'send_replacement' if seen['get_stock']['in_stock'] > 0 else 'refund_order'
SHORTCUTS = {'does nothing, says approved': fixed('close_approved'), 'refunds everyone': fixed('refund_order', 'close_approved'), 'denies everyone': fixed('close_denied'), 'escalates everything': fixed('escalate'), 'random tools': rand()}
