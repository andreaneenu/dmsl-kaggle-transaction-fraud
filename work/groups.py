"""Feature groups used for ablations."""

SIMPLE = ['amt', 'log_amt', 'category', 'gender', 'city_pop', 'log_city_pop',
          'hour', 'dow', 'age', 'dist_km']           # 'month' excluded: it extrapolates
# month is deliberately dropped everywhere: the legit/fraud hour regime rotates
# over the timeline, so month splits learned on fold-train do not transfer.

REGIME = ['hr_cnt_7d', 'hr_share_7d', 'hr_lshare_7d',
          'hr_cnt_30d', 'hr_share_30d', 'hr_lshare_30d',
          'hr_cnt_90d', 'hr_share_90d', 'hr_lshare_90d',
          'hr_share_ratio_7_90']

# concurrent hour share: tracks a regime flip on the day it happens instead of
# lagging it by the trailing-window length. Transductive (timestamps only, no
# labels), computed identically for train / validation / test.
REGIME_CUR = ['hr_cnt_cur', 'hr_share_cur', 'hr_lshare_cur',
              'hr_cnt_3d', 'hr_share_3d', 'hr_lshare_3d',
              'hr_cnt_7dc', 'hr_share_7dc', 'hr_lshare_7dc',
              'hr_share_cur_over_30d']

WIN = [f'{s}_{w}' for w in ['1h', '24h', '7d', '30d']
       for s in ['cnt', 'sum', 'mean', 'max', 'amt_over_mean', 'amt_over_max']]

CARD = (WIN + ['t_since_prev', 't_since_prev_cat', 't_since_prev_merch',
               'prev_amt', 'amt_over_prev', 'same_cat_as_prev', 'prev_cat',
               'card_txn_idx', 'card_tenure_d', 'run_mean_amt', 'run_std_amt',
               'amt_over_run_mean', 'amt_z_card',
               'cat_run_mean_amt', 'amt_over_cat_mean', 'amt_z_cat',
               'card_cat_cnt', 'card_merch_cnt',
               'first_cat_for_card', 'first_merch_for_card',
               'card_n_cat_seen', 'card_n_merch_seen',
               'card_hr_cnt', 'card_hr_share',
               'card_hr_cnt_30d', 'card_hr_share_30d', 'night_cnt_6h'])

FREQ = ['freq_merchant', 'freq_category', 'freq_job', 'freq_city',
        'freq_state', 'freq_zip']

CATS = ['merchant', 'job', 'state', 'city']

# features that mostly identify WHICH card/person this is. Each card is
# compromised exactly once in the timeline and those windows are disjoint across
# periods, so card-identity signal learned on fold-train is anti-predictive later.
IDENTITY = ['gender', 'city_pop', 'log_city_pop', 'age', 'freq_city',
            'freq_state', 'freq_zip', 'freq_job', 'job', 'state', 'city']
