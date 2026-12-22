import pandas as pd

df_a = pd.read_csv('backend/data/processed/temporal_detection/predictions_rule_A.csv')
df_b = pd.read_csv('backend/data/processed/temporal_detection/predictions_rule_B.csv')
df_c = pd.read_csv('backend/data/processed/temporal_detection/predictions_rule_C.csv')

events = [e for e in df_a['event_id'].unique() if not e.startswith('quiet')]

print(f"{'event':<22} {'raw_first':<10} {'A_act_first':<12} {'A_not_act':<12} {'B_not_act':<12} {'C_not_act':<12}")
for ev in events:
    sa = df_a[df_a['event_id'] == ev]
    sb = df_b[df_b['event_id'] == ev]
    sc = df_c[df_c['event_id'] == ev]
    
    rf = sa[sa['raw_flag'] == 1]
    rf_t = rf.iloc[0]['window_end'] if len(rf) > 0 else None
    
    act_a = sa[sa['state'] == 'EARTHQUAKE_ACTIVE']
    act_a_t = act_a.iloc[0]['window_end'] if len(act_a) > 0 else None
    
    not_act_a = len(sa[(sa['raw_flag'] == 1) & (sa['state'] != 'EARTHQUAKE_ACTIVE')])
    not_act_b = len(sb[(sb['raw_flag'] == 1) & (sb['state'] != 'EARTHQUAKE_ACTIVE')])
    not_act_c = len(sc[(sc['raw_flag'] == 1) & (sc['state'] != 'EARTHQUAKE_ACTIVE')])
    
    print(f"{ev:<22} {str(rf_t):<10} {str(act_a_t):<12} {not_act_a:<12} {not_act_b:<12} {not_act_c:<12}")

print("\nBreakdown of category for non-active flagged windows in Rule A:")
for ev in events:
    sa = df_a[df_a['event_id'] == ev]
    non_act = sa[(sa['raw_flag'] == 1) & (sa['state'] != 'EARTHQUAKE_ACTIVE')]
    for _, r in non_act.iterrows():
        print(f"  {ev}: win_end={r['window_end']}, prob={r['probability']}, cat={r['category']}, state={r['state']}")
