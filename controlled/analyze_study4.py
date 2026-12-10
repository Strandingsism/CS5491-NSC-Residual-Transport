"""Pre-registered analysis for Study 4 (Panels D and E); written before any Study 4 run.

Reads controlled/runs/{D,E}_*.json and writes controlled/analysis_study4.json.
- Panel D (Direction 1): Post-LN vs Pre-LN x {unif, front, back} FFN allocation.
- Panel E (Direction 2): 2x2 embedding decoupling factorial, 6e7 longer-training check
  for 256 vs 512, and per-cluster NLL decomposition of div_val in {1, 2, 4}.

Run from project root: .venv/Scripts/python.exe controlled/analyze_study4.py
"""
from pathlib import Path
import json
import math
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'nsc-starter'))
from nsc import original_nsc, position_example  # noqa: E402
import student_score  # noqa: E402
import v3_score  # noqa: E402

N_TOKEN, CUTOFFS = 50257, [19997, 39997, 50257]


def archive_config(cfg):
    L = len(cfg['n_head'])
    return dict(n_token=N_TOKEN, cutoffs=CUTOFFS, d_model=cfg['d_model'], n_layer=L, n_head=cfg['n_head'],
                d_inner=cfg['d_inner'], d_embed=cfg['d_embed'], div_val=cfg['div_val'], d_head=-1,
                mem_len=cfg['mem_len'], tgt_len=cfg['mem_len'])


def load_groups(prefixes=('D', 'E')):
    groups = {}
    for pref in prefixes:
        for f in sorted((HERE / 'runs').glob(f'{pref}_*.json')):
            r = json.loads(f.read_text(encoding='utf-8'))
            key = r['name'].rsplit('_s', 1)[0]
            g = groups.setdefault(key, {'config': r['config'], 'params': r['params'], 'nll': [], 'clusters': []})
            g['nll'].append(r['valid_nll'])
            if 'valid_clusters' in r:
                g['clusters'].append(r['valid_clusters'])
    for g in groups.values():
        c = archive_config(g['config'])
        norm = 'pre' if g['config'].get('pre_lnorm', False) else 'post'
        g['nsc'] = original_nsc(c)
        g['pos_example'] = position_example(c)
        g['v2'] = student_score.transport_weighted_nsc(c, norm=norm)
        g['v3'] = v3_score.score(c)
        g['mean'] = float(np.mean(g['nll']))
        g['se'] = float(np.std(g['nll'], ddof=1) / math.sqrt(len(g['nll']))) if len(g['nll']) > 1 else float('nan')
        if g['clusters']:
            n_cl = len(g['clusters'][0])
            tot_cnt = sum(x['count'] for x in g['clusters'][0])
            cl_sum = []
            for ci in range(n_cl):
                vals = [run[ci]['nll'] for run in g['clusters']]
                cnt = g['clusters'][0][ci]['count']
                cl_sum.append({
                    'range': g['clusters'][0][ci]['range'],
                    'count': cnt,
                    'weight': cnt / tot_cnt,
                    'mean_nll': float(np.mean(vals)),
                    'se': float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else float('nan'),
                })
            g['cluster_summary'] = cl_sum
    return groups


def diff(groups, a, b):
    ga, gb = groups[a], groups[b]
    return ga['mean'] - gb['mean'], math.hypot(ga['se'], gb['se'])


def main():
    G = load_groups(('D', 'E'))
    out = {'configs': {}, 'panel_D': {}, 'panel_E': {}}

    # Pooled seed SD across all multi-seed Study 4 configs
    resid = [x - np.mean(g['nll']) for g in G.values() if len(g['nll']) > 1 for x in g['nll']]
    dof = sum(len(g['nll']) - 1 for g in G.values() if len(g['nll']) > 1)
    out['seed_sd_log_ppl'] = float(math.sqrt(sum(r * r for r in resid) / dof)) if dof else float('nan')
    print(f'Study 4 pooled seed SD of log PPL = {out["seed_sd_log_ppl"]:.4f} (dof={dof})')

    for k in sorted(G):
        g = G[k]
        out['configs'][k] = {
            'mean_log_ppl': g['mean'], 'se': g['se'], 'ppl': math.exp(g['mean']), 'seeds': len(g['nll']),
            'nsc': g['nsc'], 'v2': g['v2'], 'v3': g['v3'], 'pos_example': g['pos_example'],
            'params': g['params'], 'clusters': g.get('cluster_summary'),
        }

    # --- Panel D: Direction 1 (Reordering x Normalization) ---
    d_keys = [k for k in sorted(G) if k.startswith('D_')]
    if d_keys:
        print('\n=== Panel D: Normalization x FFN Reordering (2e7 tokens) ===')
        for k in d_keys:
            g = G[k]
            print(f'  {k:14s} log PPL {g["mean"]:.4f} +- {g["se"]:.4f} (n={len(g["nll"])})  '
                  f'PPL {math.exp(g["mean"]):6.2f}  NSC {g["nsc"]:7.1f}  v2 {g["v2"]:7.1f}  l/L {g["pos_example"]:7.1f}')
    d_tests = {}
    for norm in ('post', 'pre'):
        ku, kf, kb = f'D_{norm}_unif', f'D_{norm}_front', f'D_{norm}_back'
        if {ku, kf, kb} <= set(G):
            duf, se_uf = diff(G, ku, kf)
            dub, se_ub = diff(G, ku, kb)
            dbf, se_bf = diff(G, kb, kf)
            d_tests[f'HD1_uniform_{norm}'] = {
                'unif_minus_front': duf, 'se_uf': se_uf, 'unif_beats_front_2se': duf < -2 * se_uf,
                'unif_minus_back': dub, 'se_ub': se_ub, 'unif_beats_back_2se': dub < -2 * se_ub,
                'holds': (duf < -2 * se_uf) and (dub < -2 * se_ub),
            }
            d_tests[f'reorder_{norm}_back_minus_front'] = {
                'diff': dbf, 'se': se_bf, 'z': dbf / se_bf if se_bf > 0 else float('nan'),
                'abs_within_2se': abs(dbf) <= 2 * se_bf,
                'back_beats_front_2se': dbf < -2 * se_bf,
                'front_beats_back_2se': dbf > 2 * se_bf,
            }
    if 'reorder_post_back_minus_front' in d_tests and 'reorder_pre_back_minus_front' in d_tests:
        p_d = d_tests['reorder_post_back_minus_front']
        r_d = d_tests['reorder_pre_back_minus_front']
        did = r_d['diff'] - p_d['diff']
        did_se = math.hypot(r_d['se'], p_d['se'])
        d_tests['HD2_post_near_symmetric'] = {'holds': p_d['abs_within_2se'], **p_d}
        d_tests['HD3_pre_asymmetry_v2'] = {
            'pre_back_beats_front_2se': r_d['back_beats_front_2se'],
            'pre_abs_gt_post_abs': abs(r_d['diff']) > abs(p_d['diff']),
            'did_pre_minus_post': did, 'did_se': did_se, 'did_z': did / did_se if did_se > 0 else float('nan'),
            'holds': r_d['back_beats_front_2se'] and (abs(r_d['diff']) > abs(p_d['diff'])),
        }
    out['panel_D'] = d_tests
    if d_tests:
        print('\nPanel D tests:')
        for k, v in d_tests.items():
            print(f'  {k}: {json.dumps(v)}')

    # --- Panel E: Direction 2 (Embedding Mechanism Dissection) ---
    e_keys = [k for k in ['D_post_unif', 'E_e256_decoupled', 'E_e512_tied', 'E_e512_untied',
                          'E_e256_v2', 'E_e256_v4',
                          'E_long_e256_direct', 'E_long_e512_tied', 'E_long_e512_untied'] if k in G]
    if e_keys:
        print('\n=== Panel E: Embedding Mechanism Dissection ===')
        for k in e_keys:
            g = G[k]
            print(f'  {k:20s} log PPL {g["mean"]:.4f} +- {g["se"]:.4f} (n={len(g["nll"])})  '
                  f'PPL {math.exp(g["mean"]):6.2f}  params {g["params"]["total"]/1e6:5.2f}M')
    e_tests = {}
    if {'D_post_unif', 'E_e512_tied'} <= set(G):
        d, se = diff(G, 'E_e512_tied', 'D_post_unif')
        e_tests['HE1_strict_rank256_tied512_vs_256'] = {
            'diff': d, 'se': se, 'z': d / se if se > 0 else float('nan'),
            'tied512_beats_256_2se': d < -2 * se,
            'saturation_holds_within_2se': abs(d) <= 2 * se,
        }
    if {'D_post_unif', 'E_e256_decoupled', 'E_e512_tied', 'E_e512_untied'} <= set(G):
        d_tot, se_tot = diff(G, 'E_e512_untied', 'D_post_unif')
        d_dec512, se_dec512 = diff(G, 'E_e512_untied', 'E_e512_tied')
        d_dec256, se_dec256 = diff(G, 'E_e256_decoupled', 'D_post_unif')
        d_wid_tied, se_wid_tied = diff(G, 'E_e512_tied', 'D_post_unif')
        d_wid_dec, se_wid_dec = diff(G, 'E_e512_untied', 'E_e256_decoupled')
        e_tests['HE2_decoupling_2x2'] = {
            'total_512untied_minus_256direct': {'diff': d_tot, 'se': se_tot},
            'decoupling_at_512_untied_minus_tied': {'diff': d_dec512, 'se': se_dec512, 'sig_2se': d_dec512 < -2 * se_dec512},
            'decoupling_at_256_decoupled_minus_direct': {'diff': d_dec256, 'se': se_dec256, 'sig_2se': d_dec256 < -2 * se_dec256},
            'width_effect_under_tied': {'diff': d_wid_tied, 'se': se_wid_tied},
            'width_effect_under_decoupled': {'diff': d_wid_dec, 'se': se_wid_dec},
            'share_of_total_from_decoupling_at_512': d_dec512 / d_tot if abs(d_tot) > 1e-9 else float('nan'),
            'share_of_total_from_width_under_tied': d_wid_tied / d_tot if abs(d_tot) > 1e-9 else float('nan'),
        }
    if {'E_long_e256_direct', 'E_long_e512_untied', 'D_post_unif', 'E_e512_untied'} <= set(G):
        g_short_u = G['E_e512_untied']['mean'] - G['D_post_unif']['mean']
        g_long_u = G['E_long_e512_untied']['mean'] - G['E_long_e256_direct']['mean']
        entry = {'untied_gap_2e7': g_short_u, 'untied_gap_6e7': g_long_u,
                 'untied_ratio_6e7_over_2e7': g_long_u / g_short_u if abs(g_short_u) > 1e-9 else float('nan')}
        if {'E_long_e512_tied', 'E_e512_tied'} <= set(G):
            g_short_t = G['E_e512_tied']['mean'] - G['D_post_unif']['mean']
            g_long_t = G['E_long_e512_tied']['mean'] - G['E_long_e256_direct']['mean']
            entry.update({'tied_gap_2e7': g_short_t, 'tied_gap_6e7': g_long_t,
                          'tied_ratio_6e7_over_2e7': g_long_t / g_short_t if abs(g_short_t) > 1e-9 else float('nan')})
        e_tests['HE3_length_256_vs_512'] = entry

    # HE4: per-cluster NLL decomposition of div_val=2 and div_val=4 vs div_val=1 (D_post_unif)
    if 'D_post_unif' in G and G['D_post_unif'].get('cluster_summary'):
        base_c = G['D_post_unif']['cluster_summary']
        decomp = {}
        for tag in ('E_e256_v2', 'E_e256_v4', 'E_e256_decoupled', 'E_e512_tied', 'E_e512_untied'):
            if tag in G and G[tag].get('cluster_summary'):
                cur_c = G[tag]['cluster_summary']
                tot_diff = G[tag]['mean'] - G['D_post_unif']['mean']
                rows = []
                for ci in range(len(base_c)):
                    cdiff = cur_c[ci]['mean_nll'] - base_c[ci]['mean_nll']
                    cse = math.hypot(cur_c[ci]['se'], base_c[ci]['se'])
                    wcontrib = cur_c[ci]['weight'] * cdiff
                    rows.append({
                        'cluster': ci, 'range': cur_c[ci]['range'], 'weight': cur_c[ci]['weight'],
                        'base_nll': base_c[ci]['mean_nll'], 'cur_nll': cur_c[ci]['mean_nll'],
                        'nll_diff': cdiff, 'se': cse,
                        'weighted_contrib': wcontrib,
                        'share_of_total_diff': wcontrib / tot_diff if abs(tot_diff) > 1e-9 else float('nan'),
                    })
                decomp[f'{tag}_minus_v1'] = {'total_diff': tot_diff, 'clusters': rows}
        if decomp:
            e_tests['HE4_cluster_decomposition'] = decomp
    out['panel_E'] = e_tests
    if e_tests:
        print('\nPanel E tests:')
        for k, v in e_tests.items():
            if k == 'HE4_cluster_decomposition':
                print('  HE4_cluster_decomposition:')
                for dk, dv in v.items():
                    parts = ', '.join(f'c{c["cluster"]}({c["weight"]*100:.1f}%): {c["nll_diff"]:+.4f} (contrib {c["weighted_contrib"]:+.4f}, {c["share_of_total_diff"]*100:+.1f}%)'
                                      for c in dv['clusters'])
                    print(f'    {dk:34s} total {dv["total_diff"]:+.4f} | {parts}')
            else:
                print(f'  {k}: {json.dumps(v)}')

    (HERE / 'analysis_study4.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
