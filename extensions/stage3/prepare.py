"""Build immutable, test-label-independent inputs; no training or test predictions."""
from collections import Counter, defaultdict
from pathlib import Path
import random
from src.common import ROOT, DATA, MODEL, CONFIG, read, lines, sha, sha_bytes, hashes, save, dump, validate_hashes

HERE = Path(__file__).resolve().parent
CFG = read(HERE/'config.json')
PLAN = HERE/'protocol'
RUNS = HERE/'runs'
EXT = HERE.parent
IDS = tuple(range(77))
PAIRS = ('Random', 'Pair', 'PairRemap')
REMAP = ('Remap', 'PairRemap')
WEIGHT = EXT/'data/hn_confusion_weights.json'
SOURCE = ROOT/'runs/T/validation/P.jsonl'


def init(seed):
    return ROOT/'initial' if seed == 42 else EXT/'initial'/f'seed_{seed}'


def order(seed):
    return DATA/'selected.jsonl' if seed == 42 else EXT/'data'/f'selected_seed_{seed}.jsonl'


def rng(*keys):
    return random.Random('banking77-stage3-v1/' + '/'.join(map(str, keys)))


def perm(*keys):
    return rng(*keys).sample(IDS, 77)


def mapping(codes=IDS, rows=IDS):
    if sorted(codes) != list(IDS) or sorted(rows) != list(IDS):
        raise ValueError('mapping must be bijective')
    inv = [0]*77
    for y, code in enumerate(codes):
        inv[code] = y
    return dict(code=list(codes), inverse=inv, rows=list(rows))


IDENTITY = mapping()


def sample_map(arm, recipe, uid):
    return mapping(recipe['maps'][uid]) if arm in REMAP and uid in recipe['maps'] else IDENTITY


def competitor(arm, recipe, y):
    return recipe['random' if arm == 'Random' else 'pairs'].get(str(y)) if arm in PAIRS else None


def stratify(rows, seed):
    by = defaultdict(list)
    for r in rows:
        by[r['label_id']].append(r['id'])
    n = CFG['remap_n']
    sizes = {y: divmod(len(ids)*n, len(rows)) for y, ids in by.items()}
    extra = set(sorted(IDS, key=lambda y: (-sizes[y][1], y))[:n-sum(x[0] for x in sizes.values())])
    return {uid: perm('train', seed, uid) for y in IDS for uid in
            rng('mask', seed, y).sample(sorted(by[y]), sizes[y][0]+int(y in extra))}


def make():
    val = {r['id']: r['label_id'] for r in lines(DATA/'validation.jsonl')}
    preds = lines(SOURCE)
    assert len(preds) == len(val) == 1000 and {r['id']:r['label_id'] for r in preds} == val
    counts = defaultdict(Counter)
    for r in preds:
        if r['pred'] != r['label_id']:
            counts[r['label_id']][r['pred']] += 1
    pairs = {str(y): min(c, key=lambda z: (-c[z], z)) for y, c in counts.items()
             if max(c.values()) >= CFG['min_count']}
    hard = read(WEIGHT)
    train = {r['id']:r for r in lines(DATA/'train.jsonl')}
    assert len(train) == 9003 and set(hard['weights']) == set(train) and not set(train) & set(val)
    targets = sum(str(x['label_id']) in pairs for x in train.values())
    assert (len(pairs), targets) == (33,4159)
    test_maps = {'original': IDENTITY}
    for i in range(1, CFG['permutations']+1):
        test_maps[f'code{i}'] = mapping(codes=perm('eval-code',i))
        test_maps[f'row{i}'] = mapping(rows=perm('eval-row',i))
    occupied = {tuple(m[k]) for m in test_maps.values() for k in ('code','rows')}
    assert len(occupied) == 7
    save(PLAN/'conditions.json',test_maps,immutable=True)
    save(PLAN/'selection.json',dict(source_sha=sha(SOURCE), pairs=pairs, training_n=targets,
         counts={str(y):dict(c) for y,c in counts.items()},
         hard=[x['label_id'] for x in hard['hard_classes']]), immutable=True)
    for seed in CFG['seeds']:
        rows = lines(order(seed))
        assert len(rows) == len(train) and all(train[r['id']]==r for r in rows)
        assert len(set(r['id'] for r in rows))==9003
        maps = stratify(rows,seed)
        assert len(maps)==CFG['remap_n'] and all(tuple(c) not in occupied for c in maps.values())
        random_pairs = {y:rng('random-negative',seed,y).choice([i for i in IDS if i!=int(y)]) for y in pairs}
        recipe = dict(seed=seed, maps=maps,pairs=pairs,random=random_pairs,
                      coincidences=sum(random_pairs[k]==v for k,v in pairs.items()))
        save(PLAN/f'seed_{seed}.json',recipe,immutable=True)
        print(seed,len(maps),len(pairs),targets,recipe['coincidences'])
    # Do not use test outcomes to define training. Bind test inputs by existing file digest.
    paths = [WEIGHT, SOURCE, HERE/'config.json',CONFIG/'experiment.json',CONFIG/'sources.json',
             DATA/'mapping.json',DATA/'train.jsonl',DATA/'validation.jsonl',DATA/'test.jsonl',
             PLAN/'selection.json', PLAN/'conditions.json',*MODEL.glob('*'),*(ROOT/'src').glob('*.py')]
    for seed in CFG['seeds']:
        paths.extend([order(seed),init(seed)/'adapter_model.safetensors',init(seed)/'adapter_config.json',PLAN/f'seed_{seed}.json'])
    files=hashes(paths)
    assert len(files) == len(set(x for x in paths if not x.is_dir()))
    save(PLAN/'inputs.json',files,immutable=True)


def fingerprint():
    files = read(PLAN/'inputs.json')
    validate_hashes(files)
    return sha_bytes(dump(dict(inputs=sha(PLAN/'inputs.json'), tokens=sha(DATA/'tokens.json'), code=hashes(
        [HERE/f for f in ('prepare.py','mapping.py','losses.py','train.py','evaluate.py','config.json','checks.py','pipeline.py')]))).encode())


if __name__=='__main__':
    make()
