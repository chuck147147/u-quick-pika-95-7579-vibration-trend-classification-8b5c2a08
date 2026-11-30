"""Run the entry on any example folder, without submission tooling."""
import argparse
import bisect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(source, output, reference):
    env = dict(os.environ, MAKEFUN_INPUT_DIR=str(source), MAKEFUN_OUTPUT_DIR=str(output), PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, str(Path(__file__).with_name('main.py'))], env=env, check=True)
    passed = total = 0
    for path in sorted(source.glob('*.in')):
        actual = json.loads((output / (path.stem+'.out')).read_text())
        if reference is None:
            print(path.stem, actual)
            continue
        expected = json.loads((reference / (path.stem+'.out')).read_text())
        ok = set(actual) == {'label', 'onset_time'} and actual['label'] == expected['label']
        onset = expected['onset_time']
        if onset is None:
            ok = ok and actual['onset_time'] is None
        else:
            times = json.loads(path.read_text())['timestamps']
            i = bisect.bisect_left(times, onset)
            lo, hi = times[max(0, i-1)], times[min(i, len(times)-1)]
            if i < len(times) and times[i] == onset:
                lo = hi
            ok = ok and isinstance(actual['onset_time'], (int, float)) and lo-4 <= actual['onset_time'] <= hi+4
        total += 1
        passed += ok
        print(path.stem, 'PASS' if ok else 'FAIL', actual, 'expected', expected)
    if total:
        print(f'{passed}/{total} passed')
    return passed == total


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=os.environ.get('MAKEFUN_INPUT_DIR'))
    parser.add_argument('--output', type=Path, default=os.environ.get('MAKEFUN_OUTPUT_DIR'))
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    if args.input is None:
        parser.error('Provide --input or MAKEFUN_INPUT_DIR')
    with tempfile.TemporaryDirectory() as temporary:
        output = args.output or Path(temporary)
        output.mkdir(parents=True, exist_ok=True)
        sys.exit(0 if run(args.input, output, args.reference) else 1)
