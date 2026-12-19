"""Shared partial matches for label accuracy and boundary errors."""
from collections import defaultdict
from task_tools import batches, parse_prediction
from metrics.evaluator import EarlyStoppingEvaluator

def grouped_labels(keys):
    labels = defaultdict(set)
    for *base, label in keys:
        labels[tuple(base)].add(label)
    return labels

def iou(a,b):
    intersection = min(a[1],b[1])-max(a[0],b[0])
    if intersection <= 0:
        return 0
    return intersection/(max(a[1],b[1])-min(a[0],b[0]))

def partial_pairs(pred,gold):
    exact = pred & gold
    edges = {}
    for p in sorted(pred-exact,key=lambda x:(x[-1],str(x[:-1]))):
        candidates = [g for g in gold if p[:-1]==g[:-1]]
        hits = [g for g in candidates if iou(p[-1],g[-1])>0]
        if not hits:
            continue
        edges[p] = sorted((g for g in hits if g not in exact),
                          key=lambda g:(-iou(p[-1],g[-1]),g[-1]))
    owner = {}
    def augment(p,seen):
        for g in edges[p]:
            if g in seen:
                continue
            seen.add(g)
            if g not in owner or augment(owner[g],seen):
                owner[g]=p
                return True
        return False
    for p in edges:
        augment(p,set())
    return [(p,g) for g,p in owner.items()]

def paired_labels(pred, gold):
    a,b = grouped_labels(pred),grouped_labels(gold)
    for x,y in partial_pairs(set(a),set(b)):
        assert 0 < iou(x[-1],y[-1]) < 1
        yield x[-1][0]-y[-1][0], x[-1][1]-y[-1][1], label_counts(a[x],b[y])

def partial_batches():
    for meta,rows in batches():
        group='Baseline' if meta['model'].startswith('baseline/') else 'LLM'
        ev=EarlyStoppingEvaluator()
        pairs={'Trigger':[], 'Argument':[]}
        for row in rows:
            pred,gold=parse_prediction(row['prediction']),row['gold']
            for task,extract in [('Trigger',ev.tc._extract_triggers),('Argument',ev.ac._extract_arguments)]:
                pairs[task].extend(paired_labels(extract(pred),extract(gold)))
        for task,values in pairs.items():
            metric='TC' if task=='Trigger' else 'AC'
            yield meta,group,task,metric,values


def label_counts(pred, gold):
    # Each distinct label counts independently within an identification key.
    return len(pred & gold), len(pred - gold), len(gold - pred)


def label_score(triples):
    tp = fp = fn = n = 0
    for a, b, c in triples:
        tp += a
        fp += b
        fn += c
        n += 1
    def percent(num, den):
        return 100*num/den if den else None
    return dict(eligible=n, tp=tp, fp=fp, fn=fn,
                precision_pct=percent(tp, tp+fp), recall_pct=percent(tp, tp+fn),
                f1_pct=percent(2*tp, 2*tp+fp+fn))


def matched_label_scores():
    # Same identification bases as TI/AI in 01_task_f1. Filter before scoring.
    for meta, rows in batches():
        ev = EarlyStoppingEvaluator()
        pairs = {'TC': [], 'AC': []}
        for row in rows:
            pred, gold = parse_prediction(row['prediction']), row['gold']
            for task, metric, extract in [('TC', ev.tc, ev.tc._extract_triggers),
                                          ('AC', ev.ac, ev.ac._extract_arguments)]:
                a, b = grouped_labels(extract(pred)), grouped_labels(extract(gold))
                pairs[task].extend(label_counts(a[k], b[k]) for k in a.keys() & b.keys())
                metric.update(pred, gold)
            ev.ti.update(pred, gold)
            ev.ai.update(pred, gold)
        for task, ident, full in [('TC', ev.ti, ev.tc), ('AC', ev.ai, ev.ac)]:
            result = label_score(pairs[task])
            assert result['eligible'] == ident.tp and result['tp'] == full.tp
            assert result['fp'] <= full.fp and result['fn'] <= full.fn
            yield dict(meta, task=task, **result, full_tp=full.tp, full_fp=full.fp,
                       full_fn=full.fn, full_f1_pct=100*full.f1())
