"""Run the pre-registered Study 4 controlled panels (Direction 1: Panel D; Direction 2: Panel E).

Panel D (18 runs, 2e7 tokens, seeds 0-2):
  d_model=256, n_layer=8, n_head=8, d_embed=256, div_val=1;
  norm in {post, pre} x FFN profile in {unif=[1024]*8, front=[1792]*4+[256]*4, back=[256]*4+[1792]*4}.
  Note: D_post_unif also serves as Panel E's e256_direct / e256_v1 baseline on identical hardware.

Panel E (18 runs: 15 x 2e7 tokens across seeds 0-2, plus 3 x 6e7 tokens at seed 0):
  d_model=256, n_layer=8, n_head=8, d_inner=1024, Post-LN;
  - 2x2 decoupling factorial (sharing D_post_unif as e256_direct):
      E_e256_decoupled (d_embed=256, div=1, force_proj, untied head_proj)
      E_e512_tied      (d_embed=512, div=1, tied head_proj)
      E_e512_untied    (d_embed=512, div=1, untied head_proj, archive convention)
  - Cluster NLL breakdown for div_val (sharing D_post_unif as e256_v1):
      E_e256_v2        (d_embed=256, div=2)
      E_e256_v4        (d_embed=256, div=4)
  - 3x training-length check for 256 vs 512 (6e7 tokens, seed 0):
      E_long_e256_direct_s0, E_long_e512_tied_s0, E_long_e512_untied_s0.

Finished runs (runs/<name>.json present) are skipped, so the script can be resumed safely.
Run from project root:
  .venv/Scripts/python.exe controlled/run_study4.py [--panel D E] [--dry] [--shard i/n]
"""
from pathlib import Path
import argparse
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TOKENS, LONG_TOKENS = 2e7, 6e7
BASE = dict(d_model=256, n_layer=8, n_head=8)
PROFILES = {
    'unif': ','.join(['1024'] * 8),
    'front': ','.join(['1792'] * 4 + ['256'] * 4),
    'back': ','.join(['256'] * 4 + ['1792'] * 4),
}


def runs():
    """Ordered list of (name, train.py kwargs); seeds interleaved for balanced partial progress."""
    out = []
    for seed in range(3):
        # Panel D: normalization x FFN reorder profile
        for norm in ('post', 'pre'):
            for prof, inner in PROFILES.items():
                kw = dict(BASE, d_inner=inner, d_embed=256, div_val=1, seed=seed, tokens=TOKENS)
                if norm == 'pre':
                    kw['pre_lnorm'] = True
                out.append((f'D_{norm}_{prof}_s{seed}', kw))
        # Panel E (2e7): decoupling factorial + div_val cluster breakdown
        out.append((f'E_e256_decoupled_s{seed}',
                    dict(BASE, d_inner=1024, d_embed=256, div_val=1, force_proj=True, seed=seed, tokens=TOKENS)))
        out.append((f'E_e512_tied_s{seed}',
                    dict(BASE, d_inner=1024, d_embed=512, div_val=1, tie_head_proj=True, seed=seed, tokens=TOKENS)))
        out.append((f'E_e512_untied_s{seed}',
                    dict(BASE, d_inner=1024, d_embed=512, div_val=1, seed=seed, tokens=TOKENS)))
        out.append((f'E_e256_v2_s{seed}',
                    dict(BASE, d_inner=1024, d_embed=256, div_val=2, seed=seed, tokens=TOKENS)))
        out.append((f'E_e256_v4_s{seed}',
                    dict(BASE, d_inner=1024, d_embed=256, div_val=4, seed=seed, tokens=TOKENS)))
    # Panel E (6e7): longer-training check for 256 vs 512 (tied & untied)
    out.append(('E_long_e256_direct_s0',
                dict(BASE, d_inner=1024, d_embed=256, div_val=1, seed=0, tokens=LONG_TOKENS)))
    out.append(('E_long_e512_tied_s0',
                dict(BASE, d_inner=1024, d_embed=512, div_val=1, tie_head_proj=True, seed=0, tokens=LONG_TOKENS)))
    out.append(('E_long_e512_untied_s0',
                dict(BASE, d_inner=1024, d_embed=512, div_val=1, seed=0, tokens=LONG_TOKENS)))
    return out


def build_cmd(name, kw):
    cmd = [sys.executable, str(HERE / 'train.py'), '--name', name]
    for k, v in kw.items():
        if isinstance(v, bool):
            if v:
                cmd.append(f'--{k}')
        else:
            cmd.extend([f'--{k}', str(v)])
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--panel', nargs='+', default=['D', 'E'])
    p.add_argument('--dry', action='store_true', help='list pending runs only')
    p.add_argument('--shard', default='0/1', help='i/n: run every n-th pending run starting at i')
    a = p.parse_args()
    i0, n = map(int, a.shard.split('/'))
    todo = [(name, kw) for name, kw in runs() if name[0] in a.panel]
    todo = [t for j, t in enumerate(todo) if j % n == i0 and not (HERE / 'runs' / f'{t[0]}.json').exists()]
    print(f'{len(todo)} runs pending')
    for i, (name, kw) in enumerate(todo, 1):
        cmd = build_cmd(name, kw)
        print(f'[{i}/{len(todo)}] {" ".join(cmd[2:])}', flush=True)
        if not a.dry:
            subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
