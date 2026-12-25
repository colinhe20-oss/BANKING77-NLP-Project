"""Freeze analysis definitions before leaving the independent validation gate."""
import hashlib, json
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    assert __debug__
    assert not (ROOT/'locks/test_protocol.json').exists()
    assert not list((ROOT/'data/raw').glob('test-*.parquet')) and not (ROOT/'data/test.jsonl').exists()
    report=json.loads((ROOT/'checks/recompute_validation.json').read_bytes())
    assert report['passed'] and report['n_predictions']==8000 and report['n_ids']==1000
    files=['analysis/aggregate.py','analysis/independent.py','analysis/checkpoint.py','src/metrics.py','src/evaluation.py',
           'configs/experiment.json','locks/train_protocol.json','checks/recompute_validation.json','results/validation/summary.json']
    for arm in 'STH':
        f=f'checks/cpu_checkpoint_{arm}_563.json'
        assert json.loads((ROOT/f).read_bytes())['equal_to_final_adapter']
        files.append(f)
    plan=dict(utc=datetime.now(timezone.utc).isoformat(),files={f:digest(ROOT/f) for f in files},
        source='Original 3080 labeled examples. No filtering, overlap cases listed separately.',
        primary='H-P minus T-P Accuracy. Also report S-P, macro-F1, uncalibrated 15-bin ECE and timing.',
        interval='Paired sample-ID bootstrap. RNG 2026, n=3080, repeats=10000, percentile 2.5 and 97.5.',
        calibration='Native confidence on all examples. Additional P confidence of each chosen class restricted to valid G, per weights.',
        decomposition='A + B - C and (R - G) + (P - R), same IDs per weights. R must equal G where G is valid.',
        cases='At most 2 per type and weight, highest confidence in the final chosen answer, ties by ID. Include H/T discordant examples.',
        additional_experiments=[])
    with (ROOT/'locks/analysis_protocol.json').open('xb') as f:f.write((json.dumps(plan,indent=2)+'\n').encode())
    print('analysis protocol',digest(ROOT/'locks/analysis_protocol.json'))
if __name__=='__main__':main()
