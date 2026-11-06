"""submissions.csv tracker: one row per actual Kaggle submission."""
import pandas as pd, os, time

PATH = 'submissions.csv'
COLS = ['date', 'file', 'model_features', 'cv_util_per_fraud_A', 'cv_util_per_fraud_B',
        'cv_util_A', 'cv_util_B', 'threshold', 'test_posrate', 'val_posrate',
        'public_lb', 'notes']


def add(**kw):
    row = {c: kw.get(c, '') for c in COLS}
    row['date'] = row['date'] or time.strftime('%Y-%m-%d %H:%M')
    df = pd.DataFrame([row], columns=COLS)
    df.to_csv(PATH, mode='a', header=not os.path.exists(PATH), index=False)
    print(f'logged submission -> {PATH}')
    return row


def show():
    if not os.path.exists(PATH):
        print('no submissions yet'); return
    print(pd.read_csv(PATH).to_string(index=False))
