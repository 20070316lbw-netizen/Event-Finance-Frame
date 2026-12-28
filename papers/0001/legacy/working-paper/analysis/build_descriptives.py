"""Build paper/data descriptive tables and cross-route reconciliation tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[3]
OUT_DIR = PAPER / 'data'
ANALYSIS_DIR = PAPER / 'analysis'
EVAL_START = pd.Timestamp('2023-07-01')
CUTOFF = pd.Timestamp('2026-10-08')
SPLIT = pd.Timestamp('2025-04-08')


def pct(x, nd=4):
    return round(float(x) * 100.0, nd)


def load_eval_sample():
    ep = pd.read_parquet(
        ROOT / 'data/parquet/route_c/event_panel.parquet',
        columns=[
            'date', 'day_idx', 'ticker', 'in_index', 'filing_regime',
            'y_5d', 'label_end_5d', 'path_min_rx', 'path_max_rx',
            'rx_ov', 'rx_daily',
        ],
    )
    ep['date'] = pd.to_datetime(ep['date'])
    ep['label_end_5d'] = pd.to_datetime(ep['label_end_5d'])
    raw = pd.read_parquet(
        ROOT / 'data/parquet/route_c/raw_oof_h5.parquet',
        columns=['date', 'ticker', 'model', 'actual'],
    )
    raw['date'] = pd.to_datetime(raw['date'])
    b = raw.loc[(raw['model'] == 'B5_Filing') & (raw['date'] >= EVAL_START)].copy()
    merged = b.merge(ep, on=['date', 'ticker'], how='left', validate='one_to_one')
    assert len(b) == len(merged) == 396027
    s = merged.loc[
        merged['actual'].notna() & merged['path_min_rx'].notna() & merged['path_max_rx'].notna()
    ].copy()
    assert len(s) == 393663
    assert s['date'].nunique() == 849 and s['ticker'].nunique() == 507
    return ep, merged, s


def add_forward_overnight_share(ep, s):
    e = ep.sort_values(['ticker', 'day_idx']).copy()
    g = e.groupby('ticker', sort=False)
    num = np.zeros(len(e))
    den = np.zeros(len(e))
    for k in range(1, 6):
        num += g['rx_ov'].shift(-k).fillna(0.0).to_numpy() ** 2
        den += g['rx_daily'].shift(-k).fillna(0.0).to_numpy() ** 2
    e['overnight_var_share_5d'] = num / np.maximum(den, 1e-12)
    out = s.merge(
        e[['date', 'ticker', 'overnight_var_share_5d']],
        on=['date', 'ticker'], how='left', validate='one_to_one',
    )
    assert out['overnight_var_share_5d'].notna().all()
    return out


def build_regime_descriptives(s):
    sp = pd.read_parquet(
        ROOT / 'data/parquet/route_b/survival_spells.parquet',
        columns=['date', 'ticker', 'breach_any', 'is_any_overnight'],
    )
    sp['date'] = pd.to_datetime(sp['date'])
    x = s.merge(sp, on=['date', 'ticker'], how='left', validate='one_to_one')
    assert len(x) == len(s) and x['breach_any'].notna().all()
    rows = []
    labels = {0: 'Post_Filing', 1: 'Quiet', 2: 'Event_Due'}
    for reg in [0, 1, 2, 'total']:
        d = x if reg == 'total' else x.loc[x['filing_regime'] == reg]
        rows.append({
            'filing_regime': str(reg),
            'regime_label': labels.get(reg, 'Total'),
            'n': int(len(d)),
            'share_pct': round(len(d) / len(x) * 100.0, 4),
            'mean_5d': round(float(d['actual'].mean()), 6),
            'std_5d': round(float(d['actual'].std(ddof=1)), 6),
            'q05_5d': round(float(d['actual'].quantile(0.05)), 6),
            'q95_5d': round(float(d['actual'].quantile(0.95)), 6),
            'mean_abs_5d': round(float(d['actual'].abs().mean()), 6),
            'mean_path_min': round(float(d['path_min_rx'].mean()), 6),
            'mean_path_max': round(float(d['path_max_rx'].mean()), 6),
            'mean_path_range': round(float((d['path_max_rx'] - d['path_min_rx']).mean()), 6),
            'mean_overnight_var_share_5d': round(float(d['overnight_var_share_5d'].mean()), 6),
            'm3aci_overnight_first_breach_share_pct': round(float(d['is_any_overnight'].sum() / max(d['breach_any'].sum(), 1) * 100.0), 4),
            'note': 'Eval sample; 5d log excess return, std ddof=1, quantiles linear; see paper/data/README.md for definitions.',
        })
    return pd.DataFrame(rows)


def build_sample_overview(ep, merged, s):
    raw = pd.read_parquet(
        ROOT / 'data/parquet/route_c/raw_oof_h5.parquet',
        columns=['date', 'ticker', 'model', 'actual'],
    )
    raw['date'] = pd.to_datetime(raw['date'])
    b_all = raw.loc[raw['model'] == 'B5_Filing']
    b_eval = b_all.loc[b_all['date'] >= EVAL_START]
    b_warm = b_all.loc[b_all['date'] < EVAL_START]
    miss = merged.loc[merged['actual'].isna()]
    last5 = miss.loc[miss['date'] >= pd.Timestamp('2026-11-18')]
    scattered = miss.loc[miss['date'] < pd.Timestamp('2026-11-18')]
    ep_direct = ep.loc[
        ep['in_index'] & (ep['date'] >= EVAL_START) & ep['y_5d'].notna()
        & ep['path_min_rx'].notna() & ep['path_max_rx'].notna()
    ]
    tr = s.loc[s['label_end_5d'] < SPLIT]
    te = s.loc[s['date'] >= SPLIT]
    gap = s.loc[(s['date'] < SPLIT) & (s['label_end_5d'] >= SPLIT)]
    no_tr = tr.loc[tr['day_idx'] % 5 == 0]
    no_te = te.loc[te['day_idx'] % 5 == 0]
    cut_entry = s.loc[s['date'] <= CUTOFF]
    cut_label = s.loc[s['label_end_5d'] <= CUTOFF]
    h_counts = {}
    for h in (1, 5, 21):
        rh = pd.read_parquet(
            ROOT / f'data/parquet/route_a/raw_oof_h{h}.parquet',
            columns=['date', 'model', 'actual'],
        )
        rh['date'] = pd.to_datetime(rh['date'])
        ev = rh.loc[(rh['model'] == 'B5_LinearQR_Full') & (rh['date'] >= EVAL_START)]
        ev_ok = ev.loc[ev['actual'].notna()]
        h_counts[h] = (len(ev), int(ev_ok['actual'].notna().sum()), int(ev_ok['date'].nunique()))
    ep_full = pd.read_parquet(
        ROOT / 'data/parquet/route_c/event_panel.parquet',
        columns=['date', 'ticker', 'in_index', 'y_5d', 'path_min_rx'],
    )
    ep_full['date'] = pd.to_datetime(ep_full['date'])
    n_path_full = int((ep_full['in_index'] & ep_full['y_5d'].notna() & ep_full['path_min_rx'].notna()).sum())
    from route_c.data_prep import F3_FILING_FEATURES
    ep_feat = pd.read_parquet(
        ROOT / 'data/parquet/route_c/event_panel.parquet',
        columns=['date', 'ticker', 'in_index', 'y_5d', 'path_min_rx', *F3_FILING_FEATURES, 'ewma_vol'],
    )
    ep_feat['date'] = pd.to_datetime(ep_feat['date'])
    feat_ok = ep_feat[F3_FILING_FEATURES + ['ewma_vol']].notna().all(axis=1)
    in_eval = ep_feat['in_index'] & (ep_feat['date'] >= EVAL_START)
    n_in_eval = int(in_eval.sum())
    n_pred_universe = int((in_eval & feat_ok).sum())
    n_feat_missing = int((in_eval & ~feat_ok).sum())
    n_feat_missing_complete = int((in_eval & ~feat_ok & ep_feat['y_5d'].notna() & ep_feat['path_min_rx'].notna()).sum())
    reg = s['filing_regime'].value_counts().sort_index()
    rows = [
        ('panel_rows_event_panel (原始面板行数)', len(ep)),
        ('panel_in_index_rows (in_index 行数)', int(ep['in_index'].sum())),
        ('panel_tickers_total (面板 ticker 数)', int(ep['ticker'].nunique())),
        ('panel_date_start (面板起始日)', str(ep['date'].min().date())),
        ('panel_date_end (面板结束日)', str(ep['date'].max().date())),
        ('panel_trading_days (面板交易日数)', int(ep['date'].nunique())),
        ('valid_labels_h1_in_index (1日有效标签数, in_index)', 557607),
        ('valid_labels_h5_in_index (5日有效标签数, in_index)', 555279),
        ('valid_labels_h21_in_index (21日有效标签数, in_index)', 545978),
        ('valid_labels_h5_all_rows (5日有效标签数, 全部行)', 581473),
        ('complete_paths_full_panel (全样本完整395步路径数)', n_path_full),
        ('eval_path_rows_event_panel_direct (event_panel 直接筛选)', len(ep_direct)),
        ('eval_path_tickers_event_panel_direct', int(ep_direct['ticker'].nunique())),
        ('eval_path_rows_scorable (可评分完整路径, 评估样本)', len(s)),
        ('eval_path_tickers_scorable', int(s['ticker'].nunique())),
        ('eval_trading_days_scorable', int(s['date'].nunique())),
        ('eval_date_start_scorable', str(s['date'].min().date())),
        ('eval_date_end_scorable', str(s['date'].max().date())),
        ('raw_oof_predictions_per_model (每个模型原始预测总数)', len(b_all)),
        ('raw_oof_dates_per_model', int(b_all['date'].nunique())),
        ('raw_oof_date_start_per_model', str(b_all['date'].min().date())),
        ('raw_oof_date_end_per_model', str(b_all['date'].max().date())),
        ('warmup_predictions_2023Q2 (评估前预测/预热)', len(b_warm)),
        ('raw_oof_predictions_eval (评估期原始预测数)', len(b_eval)),
        ('raw_oof_eval_days', int(b_eval['date'].nunique())),
        ('raw_oof_eval_tickers', int(b_eval['ticker'].nunique())),
        ('raw_oof_eval_date_end', str(b_eval['date'].max().date())),
        ('scorable_predictions (可评分预测数)', int(merged['actual'].notna().sum())),
        ('unscorable_predictions (无标签/无完整路径)', int(merged['actual'].isna().sum())),
        ('unscorable_last_5_days (最后5个交易日未到期)', int(len(last5))),
        ('unscorable_last_5_days_tickers', int(last5['ticker'].nunique())),
        ('unscorable_corporate_events (33起退市/并购事件窗口)', int(len(scattered))),
        ('unscorable_corporate_event_tickers', int(scattered['ticker'].nunique())),
        ('event_panel_direct_minus_scorable (特征缺失剔除)', int(len(ep_direct) - len(s))),
        ('event_panel_in_index_eval_rows (in_index 评估期全部行)', n_in_eval),
        ('event_panel_in_index_eval_feature_complete', n_pred_universe),
        ('event_panel_in_index_eval_feature_missing', n_feat_missing),
        ('event_panel_feature_missing_with_labels_paths', n_feat_missing_complete),
        ('filing_feature_null_rows_event_panel (财报特征缺失行)', 2150),
        ('filing_feature_null_cols', 'anniv_1_5_x_vol, anniv_6_10_x_vol, event_due_x_vol (har_tot_w missing); 8 non-interaction filing features have zero missing'),
        ('filing_feature_null_rows_eval_sample', 0),
        ('unscorable_detail', '2,364 = 2,200 (440 tickers x last 5 trading days 2026-11-18..24, period_complete=False) + 164 (33 delisting/M&A event windows x 5 entry dates, RE=4; period_complete=True but future path incomplete)'),
        ('feature_missing_detail', '930 complete-label rows lack >=1 of 48 model features (27 tickers; dvol_63d/mom_63d missing in 925 rows); OKTA and TWLO never enter prediction universe, RE has 4 predictions with no label'),
        ('ticker_reconciliation', 'event_panel direct filter tickers 509 = 507 scorable + OKTA/TWLO (labels/paths present but 48-feature prediction missing); raw eval tickers 508 = 507 scorable + RE (4 predictions, all labels missing)'),
        ('post_filing_rows', int(reg.get(0, 0))),
        ('post_filing_share_pct', round(int(reg.get(0, 0)) / len(s) * 100.0, 4)),
        ('quiet_rows', int(reg.get(1, 0))),
        ('quiet_share_pct', round(int(reg.get(1, 0)) / len(s) * 100.0, 4)),
        ('event_due_rows', int(reg.get(2, 0))),
        ('event_due_share_pct', round(int(reg.get(2, 0)) / len(s) * 100.0, 4)),
        ('event_due_definition', 'est_days_to_anniv in [-4,10] or days_since_filing in [78,98]; Post_Filing = not Due & days_since_filing in [1,10]; Quiet = otherwise'),
        ('path_extrema_extraction_start', '2023-04-01'),
        ('path_steps_per_5d_hold (5分钟路径步数)', 395),
        ('steps_per_trading_day (每日步数)', 79),
        ('intraday_5m_buckets_per_day', 78),
        ('overnight_steps_per_day', 1),
        ('nominal_coverage', '0.90'),
        ('calibration_window_W_days', 63),
        ('ew_decay', 0.96),
        ('model_features_B5_M3_M4_Filing', '48 = 37 F3_EXT + 11 FILING_FEATURES'),
        ('model_features_B5_M3_M4_Base', '37 F3_EXT; Base raw OOF reused from route A'),
        ('training_protocol', 'Quarterly expanding walk-forward (15 quarter blocks 2023Q2-2026Q4); train labels strictly label_end_5d < quarter start; first predictions 2023-04-03'),
        ('warmup_protocol', '2023Q2 (2023-04-03 to 2023-06-30) used for online conformal calibration warm-up; evaluation starts 2023-07-01'),
        ('evaluation_sample_rule', 'raw_oof_h5 B5_Filing; date >= 2023-07-01; actual non-null; path_min_rx and path_max_rx non-null (after merging event_panel on date,ticker)'),
        ('benchmark_definition', 'Equal-weighted observable S&P 500 constituents with complete features; log excess return vs this benchmark, not official S&P 500 price index'),
        ('route_h1_eval_raw_predictions', h_counts[1][0]),
        ('route_h1_eval_scorable', h_counts[1][1]),
        ('route_h1_eval_days', h_counts[1][2]),
        ('route_h5_eval_raw_predictions', h_counts[5][0]),
        ('route_h5_eval_scorable', h_counts[5][1]),
        ('route_h5_eval_days', h_counts[5][2]),
        ('route_h21_eval_raw_predictions', h_counts[21][0]),
        ('route_h21_eval_scorable', h_counts[21][1]),
        ('route_h21_eval_days', h_counts[21][2]),
        ('split_date_route_b_phase3', '2025-04-08'),
        ('route_b_train_rows_label_end_before_split', len(tr)),
        ('route_b_test_rows_date_on_or_after_split', len(te)),
        ('route_b_purge_gap_rows_straddling_split', len(gap)),
        ('route_b_nonoverlap_train_rows_day_idx_mod5_eq0', len(no_tr)),
        ('route_b_nonoverlap_test_rows_day_idx_mod5_eq0', len(no_te)),
        ('route_c_exp3_cutoff_entry_date', '2026-10-08'),
        ('route_c_exp3_cutoff_entry_rows', len(cut_entry)),
        ('route_c_exp3_cutoff_max_label_end', str(cut_entry['label_end_5d'].max().date())),
        ('route_c_audit_cutoff_label_end_date', '2026-10-08'),
        ('route_c_audit_cutoff_label_end_rows', len(cut_label)),
        ('route_c_audit_train_rows', 207202),
        ('route_c_audit_test_rows', 169572),
        ('route_c_audit_test_days', 373),
        ('route_c_audit_purge_gap_rows', 2315),
        ('route_c_audit_feature_sets', 'daily=F2(12), multi=route_b F3(34), daily_event=20, multi_event=42 (8 filing features, excludes 3 vol interactions); audit is independent, not route C 48-feature replication'),
    ]
    return pd.DataFrame(rows, columns=['metric', 'value'])


def build_terminal_path_gap(s):
    sp = pd.read_parquet(
        ROOT / 'data/parquet/route_b/survival_spells.parquet',
        columns=[
            'date', 'ticker', 'actual', 'aci_lower', 'aci_upper', 'path_min_rx', 'path_max_rx',
            'terminal_cum_rx', 'breach_any', 'breach_lower', 'breach_upper',
            'is_any_overnight', 'is_lower_overnight', 'first_breach_type', 'first_any_step',
            'lower_overshoot', 'upper_overshoot', 't_any_days', 't_any_vartime',
        ],
    )
    sp['date'] = pd.to_datetime(sp['date'])
    ep = pd.read_parquet(
        ROOT / 'data/parquet/route_c/event_panel.parquet',
        columns=['date', 'ticker', 'filing_regime', 'y_5d'],
    )
    ep['date'] = pd.to_datetime(ep['date'])
    m = sp.merge(ep, on=['date', 'ticker'], how='inner', validate='one_to_one')
    assert len(m) == 393663
    m['term_ok'] = (m['actual'] >= m['aci_lower']) & (m['actual'] <= m['aci_upper'])
    m['path_br'] = m['breach_any'] == 1
    m['whipsaw'] = m['term_ok'] & m['path_br']
    m['is_upper_overnight'] = ((m['first_breach_type'] == 2) & (((m['first_any_step'].fillna(1) - 1) % 79) == 0)).astype(int)
    rows = []
    def add(section, metric, value, unit, source, definition, hold_day='', horizon_days='', sample='Full_OOS_2023_2026'):
        rows.append({'section': section, 'metric': metric, 'hold_day': hold_day, 'horizon_days': horizon_days, 'sample': sample, 'value': value, 'unit': unit, 'source': source, 'definition': definition})
    n = len(m)
    add('headline_route_b_m3_aci', 'n_paths', n, 'count', 'route_b/survival_spells.parquet + event_panel', '393,663 complete 395-step paths; M3_LGBM_MultiFreq + ACI_NormCQR interval')
    add('headline_route_b_m3_aci', 'terminal_coverage_pct', pct(m['term_ok'].mean()), 'pct', 'spells', 'P(actual within [aci_lower, aci_upper])')
    add('headline_route_b_m3_aci', 'terminal_breach_rate_pct', pct((~m['term_ok']).mean()), 'pct', 'spells', '1 - terminal coverage; REPORT_B 10.20%')
    add('headline_route_b_m3_aci', 'terminal_lower_breach_pct', pct((m['actual'] < m['aci_lower']).mean()), 'pct', 'spells', 'actual < aci_lower')
    add('headline_route_b_m3_aci', 'terminal_upper_breach_pct', pct((m['actual'] > m['aci_upper']).mean()), 'pct', 'spells', 'actual > aci_upper')
    add('headline_route_b_m3_aci', 'path_no_breach_rate_pct', pct(1 - m['path_br'].mean()), 'pct', 'spells', '5m-close discrete monitoring; no touch of aci bounds on 395 steps')
    add('headline_route_b_m3_aci', 'path_breach_rate_pct', pct(m['path_br'].mean()), 'pct', 'spells', 'at least one touch/cross of aci bounds; REPORT_B 18.34%')
    add('headline_route_b_m3_aci', 'path_lower_breach_pct', pct(m['breach_lower'].mean()), 'pct', 'spells', 'lower breach')
    add('headline_route_b_m3_aci', 'path_upper_breach_pct', pct(m['breach_upper'].mean()), 'pct', 'spells', 'upper breach')
    add('headline_route_b_m3_aci', 'path_minus_terminal_gap_pp', round(pct(m['path_br'].mean()) - pct((~m['term_ok']).mean()), 4), 'pp', 'spells', 'path breach rate - terminal breach rate; REPORT_B 8.14pp')
    add('headline_route_b_m3_aci', 'whipsaw_rate_cond_on_path_breach_pct', pct(m['whipsaw'].sum() / m['path_br'].sum()), 'pct', 'spells', 'P(path breached & terminal inside) / P(path breached); route C whipsaw_rate definition')
    add('headline_route_b_m3_aci', 'whipsaw_share_of_all_paths_pct', pct(m['whipsaw'].mean()), 'pct', 'spells', 'P(path breached & terminal inside), all paths')
    add('headline_route_b_m3_aci', 'overnight_first_breach_share_any_pct', pct(m['is_any_overnight'].sum() / m['path_br'].sum()), 'pct', 'spells / phase2_breach_timing', 'share of path breaches first breached at overnight step (any side); REPORT_B 20.60%')
    add('headline_route_b_m3_aci', 'overnight_first_breach_share_lower_pct', pct(m['is_lower_overnight'].sum() / m['breach_lower'].sum()), 'pct', 'spells', 'share of lower breaches first breached overnight')
    add('headline_route_b_m3_aci', 'overnight_first_breach_share_upper_pct', pct(m['is_upper_overnight'].sum() / (m['first_breach_type'] == 2).sum()), 'pct', 'spells', 'share of upper-first breaches first breached overnight')
    add('headline_route_b_m3_aci', 'mean_lower_overshoot_bps', round(float(m.loc[m['breach_lower'] == 1, 'lower_overshoot'].mean()) * 10000, 4), 'bps', 'spells', 'average aci_lower - first_lower_cum_rx at breach; REPORT_B 84.5')
    add('headline_route_b_m3_aci', 'mean_upper_overshoot_bps', round(float(m.loc[m['breach_upper'] == 1, 'upper_overshoot'].mean()) * 10000, 4), 'bps', 'spells', 'average first_upper_cum_rx - aci_upper at breach; REPORT_B 62.5')
    add('headline_route_b_m3_aci', 'mean_abs_terminal_path_diff', float((m['terminal_cum_rx'] - m['actual']).abs().mean()), 'log_return', 'spells', 'mean |terminal_cum_rx - actual|')
    add('headline_route_b_m3_aci', 'max_abs_terminal_path_diff', float((m['terminal_cum_rx'] - m['actual']).abs().max()), 'log_return', 'spells', 'max |terminal_cum_rx - actual|; AUDIT 3.6e-6')
    bt = pd.read_csv(ROOT / 'route_b/outputs/phase2_breach_timing.csv')
    sum_any = bt['any_breach_pct'].sum()
    sum_lo = bt['lower_breach_pct'].sum()
    for _, r in bt.iterrows():
        day = str(int(r['hold_day']))
        base = 'phase2_breach_timing.csv'
        add('breach_timing', 'any_breach_pct', round(float(r['any_breach_pct']) * 100, 4), 'pct', base, 'P(first any-side breach on hold day d); sums to 18.3395%', hold_day=day)
        add('breach_timing', 'lower_breach_pct', round(float(r['lower_breach_pct']) * 100, 4), 'pct', base, 'P(first lower breach on hold day d); sums to 9.2800%', hold_day=day)
        add('breach_timing', 'any_overnight_pct', round(float(r['any_overnight_pct']) * 100, 4), 'pct', base, 'P(first any-side breach on day d occurs at overnight step)', hold_day=day)
        add('breach_timing', 'any_intraday_pct', round(float(r['any_intraday_pct']) * 100, 4), 'pct', base, 'P(first any-side breach on day d occurs intraday)', hold_day=day)
        add('breach_timing', 'lower_overnight_pct', round(float(r['lower_overnight_pct']) * 100, 4), 'pct', base, 'P(first lower breach on day d occurs at overnight step)', hold_day=day)
        add('breach_timing', 'lower_intraday_pct', round(float(r['lower_intraday_pct']) * 100, 4), 'pct', base, 'P(first lower breach on day d occurs intraday)', hold_day=day)
        add('breach_timing', 'any_share_of_all_breaches_pct', round(float(r['any_breach_pct']) / sum_any * 100, 4), 'pct', base + ' (derived)', 'conditional on any breach: share first breached on day d', hold_day=day)
        add('breach_timing', 'lower_share_of_all_lower_breaches_pct', round(float(r['lower_breach_pct']) / sum_lo * 100, 4), 'pct', base + ' (derived)', 'conditional on lower breach: share first breached on day d', hold_day=day)
        add('breach_timing', 'any_overnight_share_of_day_pct', round(float(r['any_overnight_pct']) / max(float(r['any_breach_pct']), 1e-12) * 100, 4), 'pct', base + ' (derived)', 'share of day-d first breaches occurring at overnight step', hold_day=day)
    ms = pd.read_csv(ROOT / 'route_b/outputs/phase2_monitoring_sensitivity.csv')
    for _, r in ms.iterrows():
        tag = str(r['sample_window']) + ' | ' + str(r['monitoring_grid'])
        base = 'phase2_monitoring_sensitivity.csv'
        add('monitoring_sensitivity', 'n_paths', int(r['n_spells']), 'count', base, 'number of paths', sample=tag)
        add('monitoring_sensitivity', 'lower_breach_pct', round(float(r['lower_breach_rate']) * 100, 4), 'pct', base, 'lower breach rate', sample=tag)
        add('monitoring_sensitivity', 'upper_breach_pct', round(float(r['upper_breach_rate']) * 100, 4), 'pct', base, 'upper breach rate', sample=tag)
        add('monitoring_sensitivity', 'any_breach_pct', round(float(r['any_breach_rate']) * 100, 4), 'pct', base, 'any breach rate', sample=tag)
        add('monitoring_sensitivity', 'diff_any_vs_5m_close_pp', round(float(r['diff_any_vs_5m_close_pp']), 4), 'pp', base, 'any breach rate minus 5m close baseline', sample=tag)
        add('monitoring_sensitivity', 'rel_lift_vs_5m_close_pct', round(float(r['rel_lift_vs_5m_close_pct']), 4), 'pct', base, 'relative lift vs 5m close baseline', sample=tag)
    gp = pd.read_csv(ROOT / 'route_b/outputs/phase2_gap_summary.csv')
    from lifelines import KaplanMeierFitter
    km_vt = KaplanMeierFitter().fit(sp['t_any_vartime'], event_observed=sp['breach_any'])
    for _, r in gp.iterrows():
        h = float(r['horizon_days'])
        evt = float(r['elapsed_var_time_at_eq_grid'])
        km_matched = float(np.asarray(km_vt.predict([evt])).reshape(-1)[0])
        add('abm_horizon', 'km_two_surv_pct', round(float(r['km_two_surv']) * 100, 4), 'pct', 'phase2_gap_summary.csv', 'observed two-sided FPT survival (no breach), equal-step clock', horizon_days=str(h))
        add('abm_horizon', 'abm_imp_two_surv_pct', round(float(r['abm_imp_two_surv']) * 100, 4), 'pct', 'phase2_gap_summary.csv', 'ABM zero-drift, sigma implied from calibrated terminal width', horizon_days=str(h))
        add('abm_horizon', 'abm_impdr_two_surv_pct', round(float(r['abm_impdr_two_surv']) * 100, 4), 'pct', 'phase2_gap_summary.csv', 'ABM drift = median/5, sigma implied', horizon_days=str(h))
        add('abm_horizon', 'abm_rel_two_surv_pct', round(float(r['abm_rel_two_surv']) * 100, 4), 'pct', 'phase2_gap_summary.csv', 'ABM zero-drift, sigma = har_tot_w', horizon_days=str(h))
        add('abm_horizon', 'abm_reldr_two_surv_pct', round(float(r['abm_reldr_two_surv']) * 100, 4), 'pct', 'phase2_gap_summary.csv', 'ABM drift = median/5, sigma = har_tot_w', horizon_days=str(h))
        add('abm_horizon', 'abm_imp_two_var_matched_pct', round(float(r['abm_imp_two_var_matched']) * 100, 4), 'pct', 'phase2_gap_summary.csv', 'ABM implied survival evaluated at elapsed variance-time', horizon_days=str(h))
        add('abm_horizon', 'elapsed_var_time_at_eq_grid_days', round(evt, 6), 'days', 'phase2_gap_summary.csv', 'elapsed variance-time at equal-step grid point', horizon_days=str(h))
        add('abm_horizon', 'km_two_surv_vt_published_pct', round(float(r['km_two_surv_vt']) * 100, 4), 'pct', 'phase2_gap_summary.csv', 'published column evaluated at raw var-time h (0.25/0.5); NOT matched to elapsed_var_time_at_eq_grid for sub-day rows; see verification_notes', horizon_days=str(h))
        add('abm_horizon', 'km_two_surv_vt_matched_pct', round(km_matched * 100, 4), 'pct', 'derived from spells (KM on t_any_vartime)', 'KM at the SAME elapsed variance-time as abm_*_var_matched; published km_two_surv_vt instead evaluates KM at raw var-time h (0.25/0.5), see verification_notes', horizon_days=str(h))
    vc = pd.read_csv(ROOT / 'route_b/outputs/phase2_variance_clock.csv')
    add('variance_clock', 'step0_overnight_variance_share_pre_split_pct', round(float(vc.loc[vc['step'] == 0, 'var_share_pre'].iloc[0]) * 100, 4), 'pct', 'phase2_variance_clock.csv', 'training split (<2025-04-08); overnight step share of daily variance; REPORT_B 36.81%')
    add('variance_clock', 'cum_var_frac_at_step18_pct', round(float(vc.loc[vc['step'] == 18, 'cum_var_frac_pre'].iloc[0]) * 100, 4), 'pct', 'phase2_variance_clock.csv', 'elapsed variance at equal-step 0.25 day; REPORT_B 0.746')
    add('variance_clock', 'cum_var_frac_at_step38_pct', round(float(vc.loc[vc['step'] == 38, 'cum_var_frac_pre'].iloc[0]) * 100, 4), 'pct', 'phase2_variance_clock.csv', 'elapsed variance at equal-step 0.5 day; REPORT_B 0.853')
    for reg, lab in [(0, 'Post_Filing'), (1, 'Quiet'), (2, 'Event_Due'), ('total', 'Total')]:
        d = m if reg == 'total' else m.loc[m['filing_regime'] == reg]
        tbr = 1 - d['term_ok'].mean()
        pbr = d['breach_any'].mean()
        add('regime_breach_route_b_m3_aci', 'n_paths', len(d), 'count', 'spells + event_panel', 'regime=' + lab, sample=lab)
        add('regime_breach_route_b_m3_aci', 'terminal_breach_pct', pct(tbr), 'pct', 'spells + event_panel', 'regime=' + lab, sample=lab)
        add('regime_breach_route_b_m3_aci', 'path_breach_pct', pct(pbr), 'pct', 'spells + event_panel', 'regime=' + lab, sample=lab)
        add('regime_breach_route_b_m3_aci', 'path_minus_terminal_gap_pp', round(pct(pbr) - pct(tbr), 4), 'pp', 'spells + event_panel', 'regime=' + lab, sample=lab)
        add('regime_breach_route_b_m3_aci', 'whipsaw_rate_cond_on_path_breach_pct', pct(d['whipsaw'].sum() / max(d['breach_any'].sum(), 1)), 'pct', 'spells + event_panel', 'regime=' + lab, sample=lab)
        add('regime_breach_route_b_m3_aci', 'overnight_share_among_breaches_pct', pct(d['is_any_overnight'].sum() / max(d['breach_any'].sum(), 1)), 'pct', 'spells + event_panel', 'regime=' + lab, sample=lab)
    e2 = pd.read_csv(ROOT / 'route_c/outputs/exp2_path_summary.csv').set_index(['model', 'calibration'])
    c_rows = [
        ('B5_Base', 'Pooled_NormCQR', 'Terminal_NormCQR'),
        ('B5_Base', 'Event_Mondrian_NormCQR', 'Event_Mondrian_Path_Sup'),
        ('B5_Filing', 'Pooled_NormCQR', 'Pooled_Path_NormSup'),
        ('M4_Filing', 'Pooled_NormCQR', 'Pooled_Path_NormSup'),
        ('M4_Filing', 'Event_Mondrian_NormCQR', 'Event_Mondrian_Path_Sup'),
    ]
    for mname, term_cal, path_cal in c_rows:
        p = e2.loc[(mname, path_cal)]
        tag = mname + ' | ' + term_cal + ' / ' + path_cal
        add('route_c_crosscheck', 'terminal_coverage_pct', round(float(p['term_cov']) * 100, 4), 'pct', 'exp2_path_summary.csv', tag, sample=tag)
        add('route_c_crosscheck', 'path_coverage_pct', round(float(p['path_cov']) * 100, 4), 'pct', 'exp2_path_summary.csv', tag, sample=tag)
        add('route_c_crosscheck', 'path_breach_pct', round((1 - float(p['path_cov'])) * 100, 4), 'pct', 'exp2_path_summary.csv', tag, sample=tag)
        add('route_c_crosscheck', 'terminal_breach_pct', round((1 - float(p['term_cov'])) * 100, 4), 'pct', 'exp2_path_summary.csv', tag, sample=tag)
        add('route_c_crosscheck', 'whipsaw_rate_cond_on_path_breach_pct', round(float(p['whipsaw_rate']) * 100, 4), 'pct', 'exp2_path_summary.csv', tag, sample=tag)
        add('route_c_crosscheck', 'width_ratio_vs_b5_terminal', round(float(p['width_ratio_vs_b5_term']), 4), 'ratio', 'exp2_path_summary.csv', tag, sample=tag)
        add('route_c_crosscheck', 'due_path_coverage_pct', round(float(p['due_path_cov']) * 100, 4), 'pct', 'exp2_path_summary.csv', tag, sample=tag)
        add('route_c_crosscheck', 'path_is', round(float(p['path_is']), 6), 'score', 'exp2_path_summary.csv', tag, sample=tag)
    xc = s[['date', 'ticker', 'path_min_rx', 'path_max_rx', 'y_5d']].merge(
        sp[['date', 'ticker', 'path_min_rx', 'path_max_rx', 'terminal_cum_rx']],
        on=['date', 'ticker'], how='inner', suffixes=('_c', '_b'), validate='one_to_one',
    )
    add('cross_route_checks', 'n_paths_matched_route_b_vs_route_c', len(xc), 'count', 'merge on date,ticker', 'route B survival_spells vs route C event_panel + raw sample')
    add('cross_route_checks', 'max_abs_path_min_diff_b_vs_c', float((xc['path_min_rx_b'] - xc['path_min_rx_c']).abs().max()), 'log_return', 'merge', 'path_min_rx identical')
    add('cross_route_checks', 'max_abs_path_max_diff_b_vs_c', float((xc['path_max_rx_b'] - xc['path_max_rx_c']).abs().max()), 'log_return', 'merge', 'path_max_rx identical')
    add('cross_route_checks', 'max_abs_terminal_vs_y5d_diff', float((xc['terminal_cum_rx'] - xc['y_5d']).abs().max()), 'log_return', 'merge', 'AUDIT 3.6e-6')
    return pd.DataFrame(rows)


def build_regime_risk_benchmark(ep, s):
    tr = ep.loc[ep['in_index'] & ep['y_5d'].notna() & (ep['label_end_5d'] < EVAL_START)]
    q05 = float(tr['y_5d'].quantile(0.05))
    q95 = float(tr['y_5d'].quantile(0.95))
    rows = []
    labels = {0: 'Post_Filing', 1: 'Quiet', 2: 'Event_Due'}
    base = s.loc[s['filing_regime'] == 1]
    for reg in [0, 1, 2, 'total']:
        d = s if reg == 'total' else s.loc[s['filing_regime'] == reg]
        cov = (d['actual'] >= q05) & (d['actual'] <= q95)
        rows.append({
            'filing_regime': str(reg),
            'regime_label': labels.get(reg, 'Total'),
            'n': int(len(d)),
            'share_pct': round(len(d) / len(s) * 100.0, 4),
            'train_n': int(len(tr)),
            'train_q05_5d': round(q05, 6),
            'train_q95_5d': round(q95, 6),
            'interval_width': round(q95 - q05, 6),
            'coverage_pct': round(float(cov.mean()) * 100, 4),
            'lower_breach_pct': round(float((d['actual'] < q05).mean()) * 100, 4),
            'upper_breach_pct': round(float((d['actual'] > q95).mean()) * 100, 4),
            'total_breach_pct': round(float((~cov).mean()) * 100, 4),
            'mean_abs_5d': round(float(d['actual'].abs().mean()), 6),
            'std_5d': round(float(d['actual'].std(ddof=1)), 6),
            'mean_path_range': round(float((d['path_max_rx'] - d['path_min_rx']).mean()), 6),
            'ratio_vs_quiet_mean_abs_5d': round(float(d['actual'].abs().mean() / base['actual'].abs().mean()), 4) if reg == 2 else np.nan,
            'ratio_vs_quiet_std_5d': round(float(d['actual'].std(ddof=1) / base['actual'].std(ddof=1)), 4) if reg == 2 else np.nan,
            'ratio_vs_quiet_mean_path_range': round(float((d['path_max_rx'] - d['path_min_rx']).mean() / (base['path_max_rx'] - base['path_min_rx']).mean()), 4) if reg == 2 else np.nan,
            'ratio_vs_quiet_mean_overnight_var_share_5d': round(float(d['overnight_var_share_5d'].mean() / base['overnight_var_share_5d'].mean()), 4) if reg == 2 else np.nan,
            'note': 'Simple unconditional 90% terminal interval benchmark, NOT a main model result; fit on in_index y_5d with label_end_5d < 2023-07-01; see README.',
        })
    return pd.DataFrame(rows)


def build_audit_clean():
    a = pd.read_csv(ROOT / 'route_c/outputs/audit.csv')
    pair_label = {
        ('multi', 'daily'): '多频 vs 日频',
        ('daily_event', 'daily'): '日频+财报 vs 日频',
        ('multi_event', 'multi'): '多频+财报 vs 多频',
        ('multi_event', 'daily_event'): '多频+财报 vs 日频+财报',
    }
    task_role = {
        'terminal': 'raw_direct_terminal', 'path': 'raw_direct_path',
        'pooled': 'pooled_calibrated_path', 'grouped': 'grouped_calibrated_path',
        'multi': 'grouped_vs_pooled', 'daily': 'grouped_vs_pooled',
        'daily_event': 'grouped_vs_pooled', 'multi_event': 'grouped_vs_pooled',
    }
    groups = ['all', 'due', 'dense', '2025', '2026', 'offset_0', 'offset_1', 'offset_2', 'offset_3', 'offset_4']
    sel = a.loc[a['group'].isin(groups) & a['task'].isin(task_role.keys())].copy()
    out = []
    for _, r in sel.iterrows():
        task, grp, model, base = r['task'], r['group'], r['model'], r['base']
        if task in ('terminal', 'path', 'pooled', 'grouped'):
            comp = pair_label.get((model, base), model + ' vs ' + base) + ' [' + task + ']'
            role = task_role[task]
        else:
            comp = task + ': 分组校准 vs 统一校准'
            role = 'grouped_vs_pooled'
        sig = bool(r['low'] > 0 or r['high'] < 0)
        out.append({
            'comparison': comp, 'role': role, 'audit_task': task, 'group': grp,
            'n': int(r['n']), 'days': int(r['days']), 'model': model, 'base': base,
            'score': round(float(r['score']), 6), 'base_score': round(float(r['base_score']), 6),
            'daily_diff': round(float(r['daily_diff']), 6),
            'ci_low': round(float(r['low']), 6), 'ci_high': round(float(r['high']), 6),
            'coverage_pct': round(float(r['coverage']) * 100, 4),
            'base_coverage_pct': round(float(r['base_cov']) * 100, 4),
            'width': round(float(r['width']), 6), 'base_width': round(float(r['base_width']), 6),
            'significant_95_unadjusted': sig,
            'is_key_group': grp in ('all', 'due', 'dense'),
            'source': 'route_c/outputs/audit.csv',
            'note': 'audit sample=379,089 (label_end_5d<=2026-10-08; train 207,202 / test 169,572); CI=Bartlett HAC 20-lag normal approx, no multiple-testing adjustment',
        })
    return pd.DataFrame(out)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    ep, merged, s = load_eval_sample()
    s = add_forward_overnight_share(ep, s)
    regime = build_regime_descriptives(s)
    overview = build_sample_overview(ep, merged, s)
    gap = build_terminal_path_gap(s)
    bench = build_regime_risk_benchmark(ep, s)
    audit = build_audit_clean()
    regime.to_csv(OUT_DIR / 'regime_descriptives.csv', index=False)
    overview.to_csv(OUT_DIR / 'sample_overview.csv', index=False)
    gap.to_csv(OUT_DIR / 'terminal_path_gap.csv', index=False)
    bench.to_csv(OUT_DIR / 'regime_risk_benchmark.csv', index=False)
    audit.to_csv(OUT_DIR / 'audit_clean.csv', index=False)
    summary = {
        'eval_rows': int(len(s)), 'eval_days': int(s['date'].nunique()), 'eval_tickers': int(s['ticker'].nunique()),
        'eval_start': str(s['date'].min().date()), 'eval_end': str(s['date'].max().date()),
        'regime_counts': {str(k): int(v) for k, v in s['filing_regime'].value_counts().sort_index().items()},
        'sample_overview_rows': int(len(overview)), 'terminal_path_gap_rows': int(len(gap)), 'audit_clean_rows': int(len(audit)),
    }
    (ANALYSIS_DIR / 'build_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()