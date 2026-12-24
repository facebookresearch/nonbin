#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This script generates LaTeX source for incorporating figures into the paper,
with the captions including values of the corresponding Kuiper metrics and
their scaled versions and asymptotic P-values. Make sure to run
```
cd ../nonbin
python common/submit.py \
    --config helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml
python helpsteer2/pipeline/calibration.py \
    --config helpsteer2/experiments/helpsteer2_gpt_oss_120b.yaml
```
before running this script.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import json


# Set the filename for the LaTeX file importing the figures.
figures = 'figures.tex'
# Read the json source for metrics of calibration into a Python data structure.
filename = '../nonbin/helpsteer2/runs/helpsteer2_gpt_oss_120b/'
filename += 'results_0_to_1000.json'
with open(filename, 'r') as f:
    results_string = f.read()
results = json.loads(results_string)['results']
# Open for writing the LaTeX source required for displaying the figures.
with open(figures, 'w') as figs:
    # Write out the copyright header.
    figs.write('%\n')
    figs.write('% Copyright (c) Meta Platforms, Inc. and affiliates.\n')
    figs.write('%\n')
    figs.write(
        '% This source code is licensed under the MIT license '
        + 'found in the LICENSE file\n')
    figs.write('% in the root directory of this source tree.\n')
    figs.write('%\n\n')
    for result in results:
        if (
                result['divergence'] in ['absval', 'square']
                and result['weighting'] == 'uniform'
                and result['criterion'] != 'overall'):
            # Extract variables.
            criterion = result['criterion']
            di = result['divergence']
            kuiper = result['kuiper']
            kolmogorov_smirnov = result['kolmogorov_smirnov']
            scale = result['scale']
            p_kuiper = result['p_kuiper']
            p_kolmogorov_smirnov = result['p_kolmogorov_smirnov']
            scaled_kuiper = kuiper / scale
            scaled_kolmogorov_smirnov = kolmogorov_smirnov / scale
            # Print the variables.
            print(f'criterion = {criterion}')
            print(f'di = {di}')
            print(f'kuiper = {kuiper}')
            print(f'kolmogorov_smirnov = {kolmogorov_smirnov}')
            print(f'scale = {scale}')
            print(f'p_kuiper = {p_kuiper}')
            print(f'p_kolmogorov_smirnov = {p_kolmogorov_smirnov}')
            print()
            # Associate the corresponding filename.
            filename = '../nonbin/helpsteer2/runs/'
            filename += 'helpsteer2_gpt_oss_120b/figures/0_to_1000/'
            filename += 'openai_gpt-oss-120b/template__'
            filename += criterion + '__' + di + '__0_to_1000__'
            filename += 'uniform.pdf'
            # Write out the headers for the figure.
            figs.write('\\begin{figure}\n')
            figs.write('\\begin{centering}\n')
            # Write out the includegraphics statement.
            figs.write('\\parbox{.9\\textwidth}\n')
            figs.write('{\\includegraphics[width=.9\\textwidth]')
            figs.write('{' + filename + '}}\n')
            # Write out the caption.
            figs.write('\\caption{')
            figs.write('Is the response ' + criterion + '?\n')
            if di == 'absval':
                figs.write('Here, the distance function $d$')
            elif di == 'square':
                figs.write('Here, the divergence $d$')
            figs.write(' from Section~\\ref{methods} is ')
            if di == 'absval':
                figs.write('$d(R,Q) = |R-Q|$. \n')
            elif di == 'square':
                figs.write('$d(R,Q) = |R-Q|^2$. \n')
            form = '{:.4f}'
            figs.write('The Kuiper metric is ')
            figs.write(form.format(kuiper) + ' / $\\sigma$ = ')
            figs.write(form.format(scaled_kuiper) + '.\n')
            figs.write('The associated asymptotic P-value is ')
            if abs(p_kuiper) < 1e-4:
                figs.write('0 to better than 4-digit precision')
            else:
                figs.write(form.format(abs(p_kuiper)))
            figs.write('.}\n')
            # Write out the label.
            figs.write('\\label{' + criterion + '_' + di + '}\n')
            # Write out the end of the figure environment.
            figs.write('\\end{centering}\n')
            figs.write('\\end{figure}\n')
            figs.write('\n')
