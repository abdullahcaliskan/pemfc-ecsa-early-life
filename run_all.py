"""Run the full analysis in the order used for the manuscript.

Usage
-----
    python run_all.py                 # modeling + figures, starting from the processed tables in audit_v2_1/
    python run_all.py --with-data     # first rebuild audit_v2_1/ from the raw figshare archive in ./25450177/
    python run_all.py --skip-figures

The random-label refits (step 05) are slow. If permutation_batches/*.csv already exist they are reused;
delete those files to recompute them from scratch.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MOD = ROOT / 'modeling_phase_1_1' / 'scripts'
FIG = ROOT / 'figures' / 'scripts'


def run(script, *args):
    print(f'\n>>> {script.relative_to(ROOT)} {" ".join(args)}', flush=True)
    subprocess.run([sys.executable, str(script), *args], check=True, cwd=script.parent)


ap = argparse.ArgumentParser()
ap.add_argument('--with-data', action='store_true', help='rebuild audit_v2_1/ from ./25450177/ (raw figshare archive)')
ap.add_argument('--skip-figures', action='store_true')
a = ap.parse_args()

if a.with_data:
    if not (ROOT / '25450177' / '01-Data').exists():
        sys.exit('Raw archive not found: download figshare 10.6084/m9.figshare.25450177 and extract it to ./25450177/')
    run(ROOT / 'audit_v2_1' / 'scripts' / 'run_v2_1.py')

run(MOD / '01_prepare_data.py')
run(MOD / '02_loeo_confirmatory.py')
run(MOD / '03_domain_shift_holdouts.py')
run(MOD / '04_paired_statistics.py')
for start in (1, 26, 51, 76):
    run(MOD / '05_permutation_batches.py', '--start', str(start), '--count', '25')
run(MOD / '06_gpr_uncertainty.py')
run(MOD / '07_generate_figures.py')
run(MOD / '08_build_report.py')
run(MOD / '09_residual_diagnostics.py')

if not a.skip_figures:
    for s in ['fig2_dataset_overview.py', 'fig3_model_comparison.py', 'fig4_loeo_prediction_residuals.py',
              'fig5_ablation.py', 'fig6_stress_holdout.py']:
        run(FIG / s)

print('\nDone.')
