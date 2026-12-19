"""ATLAS: deterministic SIMT timing model. Time is measured in model ticks."""
from dataclasses import dataclass, field
from collections import Counter, OrderedDict, defaultdict
import heapq
import json
import random
from pathlib import Path

POLICIES = ('rr','greedy','pressure','rescue','joint')

@dataclass(frozen=True)
class Machine:
    sms: int = 2
    width: int = 32
    max_warps: int = 24
    registers: int = 32768
    scratch: int = 49152
    issue: int = 2
    alu_units: int = 2
    load_units: int = 1
    alu_latency: int = 4
    sector: int = 32
    l1_sets: int = 32
    l1_ways: int = 4
    l1_latency: int = 12
    l2_sets: int = 512
    l2_ways: int = 8
    l2_latency: int = 64
    dram_latency: int = 240
    banks: int = 8
    bank_interval: int = 8
    mshrs: int = 32
    pressure_pct: int = 65
    age_limit: int = 64

    def __post_init__(self):
        if any(type(v) != int or v < 1 for v in vars(self).values()):
            raise ValueError('positive integer machine parameters required')
        if self.sector%4 or self.pressure_pct>100:
            raise ValueError('invalid sector or pressure_pct')

    def occupancy(self, warps, regs, shared):
        if min(warps,regs) < 1 or shared < 0:
            raise ValueError('bad CTA resources')
        cap = min(self.max_warps//warps, self.registers//(warps*self.width*regs))
        if shared:
            cap = min(cap,self.scratch//shared)
        if cap < 1:
            raise ValueError('CTA exceeds available resources')
        return cap

@dataclass(frozen=True)
class Op:
    kind: str
    dst: int = -1
    src: tuple = ()
    addresses: tuple = ()
    active: int = 0

def sectors(addresses, size):
    return tuple(dict.fromkeys(a//size for a in addresses))

def validate(blocks, m):
    if not blocks or not blocks[0]:
        raise ValueError('empty grid')
    for block in blocks:
        if len(block)!=len(blocks[0]) or len({sum(o.kind=='bar' for o in w) for w in block})!=1:
            raise ValueError('inconsistent block size or barrier count')
        for w in block:
            if not w:
                raise ValueError('empty warp')
            for o in w:
                if o.kind not in ('bar','ld','alu') or not 0<=o.active<=m.width:
                    raise ValueError(o)
                if o.kind=='ld':
                    if not 1<=len(o.addresses)<=m.width or any(a<0 or a%4 for a in o.addresses):
                        raise ValueError('invalid lane addresses')
                if o.kind!='bar' and o.dst<0:
                    raise ValueError('missing destination')

def read_trace(path):
    return [[[Op(**op) for op in warp] for warp in block] for block in json.loads(Path(path).read_text())]

def workload(name, m, seed=0, blocks=8, warps=4, rounds=10):
    """Address streams are byte addresses of aligned 32-bit words."""
    rng = random.Random(seed)
    grid = []
    for b in range(blocks):
        cta = []
        for w in range(warps):
            ops = []
            wid = b*warps+w
            skew = rng.randrange(1,5)
            for i in range(rounds):
                base = (i*blocks*warps+wid)*m.width*8
                n = m.width
                stride = 1
                compute = 2
                if name.startswith('stride'):
                    stride = int(name[6:])
                elif name=='tile':
                    base = (b*3 + i%3)*m.width
                elif name=='mixed':
                    stride = 8 if w%3==0 else 1
                    compute = skew if w%3 else 1
                elif name=='scatter':
                    stride = rng.choice([1,2,4,8])
                    n = rng.randint(max(1,n//3),n)
                elif name=='phase':
                    stride = 8 if (i//3+w)%3==0 else 1
                    compute = skew
                elif name=='barrier':
                    stride = 6 if w==warps-1 else 1
                    compute = skew*2 if w==warps-1 else 1
                elif name=='hotcold':
                    if w%2:
                        base = (b*4+i%4)*m.width
                    else:
                        base += 2**25
                        stride = 4
                elif name=='compute':
                    compute = 32
                    base = wid*m.width
                else:
                    raise ValueError(name)
                addr = tuple(4*(base+lane*stride) for lane in range(n))
                # Two independent loads can overlap across iterations when unrolled.
                d = i%2
                ops.append(Op('ld',d,(),addr))
                if name=='mixed' and i%2==0 and i+1<rounds:
                    continue
                src = (0,1) if name=='mixed' and i%2 else (d,)
                for k in range(compute):
                    ops.append(Op('alu',2,src if k==0 else (2,),active=n))
                if name in ('barrier','phase','tile') and i%3==2:
                    ops.append(Op('bar'))
            cta.append(ops)
        grid.append(cta)
    return grid

class Cache:
    def __init__(self, sets, ways):
        self.lines = [OrderedDict() for _ in range(sets)]
        self.ways = ways

    def hit(self, tag):
        row = self.lines[tag%len(self.lines)]
        if tag not in row:
            return False
        row.move_to_end(tag)
        return True

    def fill(self, tag):
        row = self.lines[tag%len(self.lines)]
        row[tag] = True
        row.move_to_end(tag)
        if len(row)>self.ways:
            row.popitem(last=False)

class Memory:
    def __init__(self,m,stats):
        self.m,self.stats = m,stats
        self.l1 = [Cache(m.l1_sets,m.l1_ways) for _ in range(m.sms)]
        self.l2 = Cache(m.l2_sets,m.l2_ways)
        self.banks = [0]*m.banks
        self.pending = [{} for _ in range(m.sms)]
        self.shared = {}
        self.events = []

    def drain(self,t):
        while self.events and self.events[0][0]<=t:
            end,sm,tag = heapq.heappop(self.events)
            if sm<0:
                self.l2.fill(tag)
                del self.shared[tag]
            else:
                self.l1[sm].fill(tag)
                del self.pending[sm][tag]

    def access(self, sm, tag, t):
        m,s = self.m,self.stats
        p = self.pending[sm]
        if tag in p:
            s['merged'] += 1
            return p[tag]
        if self.l1[sm].hit(tag):
            s['l1_hits'] += 1
            return t+m.l1_latency
        if len(p)>=m.mshrs:
            return None
        s['l1_misses'] += 1
        if tag in self.shared:
            end = self.shared[tag]
            s['l2_merged'] += 1
        elif self.l2.hit(tag):
            end = t+m.l2_latency
            s['l2_hits'] += 1
        else:
            bank = tag%m.banks
            start = max(self.banks[bank],t)
            self.banks[bank] = start+m.bank_interval
            s['queue_ticks'] += start-t
            s['dram'] += 1
            end = start+m.dram_latency
            self.shared[tag] = end
            heapq.heappush(self.events,(end,-1,tag))
        p[tag] = end
        heapq.heappush(self.events,(end,sm,tag))
        s['peak_mshr'] = max(s['peak_mshr'],len(p))
        return end

@dataclass
class Warp:
    uid: int
    bid: int
    ops: list
    pc: int = 0
    ready: dict = field(default_factory=dict)
    waiting: bool = False
    predicted: float = 4
    tags: tuple = ()
    finish: int = 0
    eligible: int = 0
    blocked: int = 0
    birth: int = 0

    def wake(self):
        if self.pc==len(self.ops):
            return self.finish
        o = self.ops[self.pc]
        if o.kind=='bar':
            return self.finish
        return max(self.blocked, 0 if self.tags else self.ready.get(o.dst,0),
                   max((self.ready.get(r,0) for r in o.src),default=0))

def simulate(grid,m=Machine(),policy='rr',regs=32,shared=4096,log=None):
    validate(grid,m)
    if policy not in POLICIES+('drain',):
        raise ValueError(policy)
    size = len(grid[0])
    cap = m.occupancy(size,regs,shared)
    s = Counter()
    mem = Memory(m,s)
    resident = [dict() for _ in range(m.sms)]
    cursor = [-1]*m.sms
    last = [-1]*m.sms
    durations = []
    t = 0
    admitted = list(range(m.sms))
    while True:
        mem.drain(t)
        any_issue = False
        future = []
        for sm in range(m.sms):
            pool = resident[sm]
            waiters = Counter()
            for bid,group in list(pool.items()):
                waiters[bid] = sum(w.waiting for w in group)
                if waiters[bid]==size:
                    for w in group:
                        w.waiting = False
                        w.eligible = t
                        s['barrier_wait'] += t-w.finish
                    waiters[bid] = 0
                if all(w.pc==len(w.ops) and w.finish<=t and not w.waiting for w in group):
                    durations.append(t-group[0].birth)
                    del pool[bid]
                    continue
            # Static round-robin CTA placement. Preserve SM parallel admission.
            while len(pool)<cap:
                bid = admitted[sm]
                if bid>=len(grid):
                    break
                pool[bid] = [Warp(bid*size+i,bid,ops,birth=t,eligible=t)
                             for i,ops in enumerate(grid[bid])]
                admitted[sm] = bid+m.sms
            ready = []
            for group in pool.values():
                for w in group:
                    if w.waiting:
                        continue
                    wake = w.wake()
                    if wake>t:
                        future.append(wake)
                    elif w.pc<len(w.ops):
                        ready.append(w)
            def rank(w):
                age = t-max(w.eligible,w.wake())
                turn = (w.uid-cursor[sm]-1)%(len(grid)*size)
                if policy=='rr':
                    return (turn,)
                if policy=='greedy':
                    return (w.uid!=last[sm],w.uid)
                if policy=='drain':
                    return (age<m.age_limit, -age if age>=m.age_limit else 0,
                            not bool(w.tags),turn)
                danger = len(mem.pending[sm])*100 >= m.mshrs*m.pressure_pct
                cost = w.predicted if danger and w.ops[w.pc].kind=='ld' else 0
                return (age<m.age_limit, -age if age>=m.age_limit else 0,
                        -waiters[w.bid] if policy!='pressure' else 0,
                        cost if policy!='rescue' else 0, turn)
            slots = {'ld':m.load_units,'alu':m.alu_units,'bar':m.issue}
            issued = 0
            for w in sorted(ready,key=rank):
                o = w.ops[w.pc]
                if not slots[o.kind]:
                    continue
                if o.kind=='ld':
                    if not w.tags:
                        w.tags = sectors(o.addresses,m.sector)
                        w.predicted = (w.predicted+len(w.tags))/2
                    count = 0
                    for tag in w.tags:
                        end = mem.access(sm,tag,t)
                        if end is None:
                            break
                        w.finish = max(w.finish,end)
                        w.ready[o.dst] = max(w.ready.get(o.dst,0),end)
                        count += 1
                    s['sectors'] += count
                    w.tags = w.tags[count:]
                    if w.tags:
                        s['mshr_retries'] += 1
                        w.blocked = min(mem.pending[sm].values())
                        future.append(w.blocked)
                        if not count:
                            continue
                    else:
                        w.finish = max(w.finish,t+1)
                        s['requested_bytes'] += 4*len(o.addresses)
                elif o.kind=='alu':
                    w.ready[o.dst] = t+m.alu_latency
                    w.finish = max(w.finish,t+m.alu_latency)
                else:
                    w.waiting = True
                    w.finish = t+1
                if log is not None:
                    log.append((t,sm,w.uid,w.pc,o.kind,len(w.tags)))
                if not w.tags:
                    s['instructions'] += 1
                    s['lane_ops'] += len(o.addresses) or o.active or m.width
                    w.pc += 1
                w.eligible = t+1
                issued += 1
                any_issue = True
                slots[o.kind] -= 1
                cursor[sm] = last[sm] = w.uid
                if issued==m.issue:
                    break
            s['issue_slots_used'] += issued
        if not any(resident):
            break
        if any_issue:
            t += 1
        elif future:
            t = min(future)
        else:
            raise RuntimeError('deadlock')
    assert len(durations)==len(grid) and not mem.events
    assert s['sectors']==s['l1_hits']+s['l1_misses']+s['merged']
    return dict(s,cycles=t,ipc=s['instructions']/t,cta_capacity=cap,
                max_cta_ticks=max(durations),mean_cta_ticks=sum(durations)/len(durations),
                utilization=s['issue_slots_used']/(m.sms*t*m.issue),
                lane_efficiency=s['lane_ops']/(m.width*s['instructions']))
