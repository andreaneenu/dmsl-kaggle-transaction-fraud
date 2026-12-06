"""Verify a fresh clone is ready to run, before committing 45 minutes to it.

    python check_setup.py

Checks the Python packages, locates the two competition CSVs, and confirms they
are the expected files (row counts, columns, and the specific Excel corruption
in fraudTest.csv that the pipeline relies on handling).
"""
import sys, os, importlib

ROOT = os.path.dirname(os.path.abspath(__file__))
EXPECT = {
    'fraudTrain.csv': dict(rows=1402996, ncol=23, has_label=True),
    'fraudTest.csv':  dict(rows=469843,  ncol=22, has_label=False),
}
PKGS = [('lightgbm', '4.0'), ('xgboost', '2.0'), ('catboost', '1.2'),
        ('sklearn', '1.3'), ('pandas', '2.0'), ('numpy', '1.24'),
        ('pyarrow', '12.0'), ('matplotlib', '3.7'), ('scipy', '1.10')]
ok = True


def say(good, msg):
    global ok
    print(('  OK   ' if good else '  FAIL ') + msg)
    if not good:
        ok = False


print('Python', sys.version.split()[0])
if sys.version_info < (3, 10):
    say(False, 'Python 3.10+ required')

print('\nPackages:')
for mod, want in PKGS:
    try:
        m = importlib.import_module(mod)
        say(True, f'{mod:12s} {getattr(m, "__version__", "?"):10s} (need >= {want})')
    except ImportError:
        say(False, f'{mod:12s} MISSING   -> pip install -r requirements.txt')

print('\nData:')
folder = None
for cand in ('data', 'transaction-fraud-detection'):
    if os.path.exists(os.path.join(ROOT, cand, 'fraudTrain.csv')):
        folder = os.path.join(ROOT, cand); break
if folder is None:
    say(False, 'fraudTrain.csv / fraudTest.csv not found. '
               f'Download them from the Kaggle Data tab into {os.path.join(ROOT, "data")}'
               ' -- see data/README.md')
else:
    say(True, f'found in {folder}')
    for name, exp in EXPECT.items():
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            say(False, f'{name} missing'); continue
        with open(p, encoding='utf-8') as fh:
            header = fh.readline().rstrip('\n').split(',')
            rows = sum(1 for _ in fh)
        say(rows == exp['rows'],
            f'{name:16s} {rows:,} rows (expect {exp["rows"]:,})')
        say(len(header) == exp['ncol'],
            f'{name:16s} {len(header)} columns (expect {exp["ncol"]})')
        say(('is_fraud' in header) == exp['has_label'],
            f'{name:16s} is_fraud {"present" if exp["has_label"] else "absent"} as expected')

    # the Excel damage the pipeline is built around
    p = os.path.join(folder, 'fraudTest.csv')
    if os.path.exists(p):
        with open(p, encoding='utf-8') as fh:
            head = fh.readline().split(',')
            i = head.index('cc_num')
            bad = sum('E+' in line.split(',')[i] for _, line in zip(range(5000), fh))
        say(bad > 4000,
            f'fraudTest.csv cc_num is Excel-mangled ({bad}/5000 sampled rows) '
            '-- expected; handled by work/prep.py')

print('\nGenerated on first run (not in git):')
for f in ['work/raw.parquet', 'work/feat.parquet',
          'work/p_test_sprint6_bilat_blend.npy', 'work/p_test_sprint6_causal_blend.npy',
          'work/p_test.npy']:
    print(f'  {"present" if os.path.exists(os.path.join(ROOT, f)) else "will be built":14s} {f}')

print('\n' + ('READY.  Full Sprint 6:  python work/run_sprint6_champion.py\n'
              '        Baseline:       python train.py   then   python predict_window.py'
              if ok else 'NOT READY -- fix the FAIL lines above.'))
sys.exit(0 if ok else 1)
