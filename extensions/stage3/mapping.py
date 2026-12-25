"""Semantic labels are distinct from answer codes and option positions."""
from copy import copy
from src.data import HEADER
from .prepare import IDENTITY, competitor, sample_map


def options(prompt, mapping):
    return HEADER + '\n'.join(
        f"[{mapping['code'][y]+1:02d}] {prompt.mapping[y]['display']}" for y in mapping['rows']
    ) + '\n\nCustomer message\n'


def mapped_prompt(prompt, mapping):
    obj = copy(prompt)
    obj.options = options(prompt, mapping)
    return obj


def encode_rows(prompt, rows, recipe, arm, weights):
    samples = []
    for start in range(0,len(rows),64):
        batch = rows[start:start+64]
        metas, texts = [], []
        for r in batch:
            uid, y = r['id'], r['label_id']
            m = sample_map(arm, recipe, uid)
            neg = competitor(arm, recipe, y)
            target = m['code'][y]
            rival = m['code'][neg] if neg is not None else -1
            assert rival != target and m['inverse'][target] == y
            metas.append((uid,target,rival,weights[uid] if arm == 'HN_C' else 1.))
            texts.append(mapped_prompt(prompt,m).render(r['text']))
        tokens = prompt.tok(texts,add_special_tokens=False,truncation=False,return_attention_mask=False)['input_ids']
        samples.extend((uid,t,y,c,w) for (uid,y,c,w),t in zip(metas,tokens,strict=True))
    return samples


def restore(record, mapping):
    inv, code = mapping['inverse'], mapping['code']
    out = dict(record)
    out['gold_code'] = record['label_id']
    out['pred_code'] = record['pred']
    for k in ('label_id','pred','q_top','r'):
        if k in record:
            z = record[k]
            if z == -1 and k == 'pred' and not record['valid']:
                continue
            if not 0 <= z < 77:
                raise ValueError(k)
            out[k] = inv[z]
    for k in ('p','q','scores'):
        if k in record:
            out[k] = [record[k][j] for j in code]
    # legal_log_p and raw text always remain in code space.
    return out
