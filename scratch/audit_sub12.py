import pandas as pd, numpy as np

s09 = pd.read_csv('subs/sub09_window_smooth01_min20.csv')
s12 = pd.read_csv('subs/sub12_bilateral_sprint3.csv')
df = pd.read_parquet('work/feat.parquet')
te = df[df.is_test == 1].reset_index(drop=True)
p_new = np.load('work/p_test_bilateral_sprint3.npy')
te['p_new'] = p_new

s09_only = (s09.is_fraud == 1) & (s12.is_fraud == 0)
s12_only = (s09.is_fraud == 0) & (s12.is_fraud == 1)

print('=== Newly Flagged in sub12 (58 txns) ===')
new_cards = te.loc[s12_only, 'card_code'].unique()
print(f'Across {len(new_cards)} cards: {new_cards}')
for c in new_cards:
    rows = te.loc[s12_only & (te.card_code == c), ['ID', 'unix_time', 'hour', 'amt', 'category', 'p_new']]
    print(f'\nCard {c} ({len(rows)} newly flagged):')
    print(rows.to_string())

print('\n=== Unflagged in sub12 (302 txns) Summary ===')
unfl = te.loc[s09_only]
print(f'Mean amount: ${unfl.amt.mean():.2f}, Median amount: ${unfl.amt.median():.2f}')
print(f'Mean p_new:  {unfl.p_new.mean():.4f}, Median p_new:  {unfl.p_new.median():.4f}')
print(f'Amount < $10: {(unfl.amt < 10).sum()} / {len(unfl)} ({(unfl.amt < 10).mean():.1%})')
print(f'Amount < $25: {(unfl.amt < 25).sum()} / {len(unfl)} ({(unfl.amt < 25).mean():.1%})')

# Check Card 868 and 343 lengths
print('\n=== Verify Long Bursts Protection ===')
for c in [868, 343]:
    cnt_09 = s09.loc[te.card_code == c, 'is_fraud'].sum()
    cnt_12 = s12.loc[te.card_code == c, 'is_fraud'].sum()
    print(f'Card {c}: sub09 len = {cnt_09}, sub12 len = {cnt_12}')
