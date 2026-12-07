"""Selection never accepts candidate labels; budgets count unique units."""
import numpy as np


def select_units(units, *, selected, count, strategy, seed, scores=None, features=None):
    if count<0: raise ValueError('negative acquisition count')
    units = np.asarray(units, dtype=str)
    chosen = set(selected)
    unique = sorted(set(units)-chosen)
    count = min(count,len(unique))
    if not count: return []
    rng = np.random.default_rng(seed)
    if strategy=='random': return rng.choice(unique,size=count,replace=False).tolist()
    if strategy=='uncertainty':
        scores = np.asarray(scores,dtype=float)
        if scores.shape!=units.shape or not np.isfinite(scores).all(): raise ValueError('finite per-window scores required')
        # Multiple representations of one unit count once, with max priority.
        aggregated = {u:float(scores[units==u].max()) for u in unique}
        return sorted(unique,key=lambda u:(-aggregated[u],u))[:count]
    if strategy=='diversity':
        features = np.asarray(features,dtype=float)
        if len(features)!=len(units) or not np.isfinite(features).all(): raise ValueError('finite features required')
        features = features.reshape(len(units),-1)
        # Stable first representation for each unique center.
        indices = {u:int(np.flatnonzero(units==u)[0]) for u in set(units)}
        pool = np.array([features[indices[u]] for u in unique])
        existing = [features[indices[u]] for u in chosen if u in indices]
        distance = np.full(len(pool),np.inf)
        for vector in existing: distance = np.minimum(distance,np.sum((pool-vector)**2,axis=1))
        picks=[]
        for _ in range(count):
            i = int(np.argmax(distance)) if existing or picks else int(rng.integers(len(pool)))
            picks.append(i)
            distance = np.minimum(distance,np.sum((pool-pool[i])**2,axis=1))
            distance[picks] = -np.inf
        return [unique[i] for i in picks]
    raise ValueError('unknown acquisition strategy')


def label_savings(budgets, reference_errors, method_errors, threshold):
    budgets = np.asarray(budgets,dtype=float)
    reference, method = np.asarray(reference_errors,dtype=float), np.asarray(method_errors,dtype=float)
    if budgets.ndim!=1 or reference.shape!=budgets.shape or method.shape!=budgets.shape:
        raise ValueError('learning curve shape mismatch')
    if not np.isfinite(budgets).all() or np.any(budgets<=0) or np.any(np.diff(budgets)<=0):
        raise ValueError('budgets must be positive and increasing')
    def reached(errors):
        hits = np.flatnonzero(np.isfinite(errors)&(errors<=threshold))
        return float(budgets[hits[0]]) if len(hits) else None
    r, m = reached(reference), reached(method)
    status = 'reference_not_reached' if r is None else ('method_not_reached' if m is None else 'reached')
    return dict(status=status, reference_budget=r, method_budget=m, threshold=float(threshold),
                saving_percent=100*(r-m)/r if r is not None and m is not None else None)
