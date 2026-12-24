#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This script generates LaTeX source for tables, based on uci_ml_repo.py having
run for four datasets -- "Car Evaluation," "Wine Quality," "Energy Efficiency,"
and "Travel Review Ratings." Be sure to process all those datasets first,
before running the present script.

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

from glob import glob
import pickle


def common(entry, key, reweighted, di_func, weighted, scaled):
    """
    checks whether key, reweighted, di_func, weighted, and scaled are in entry

    Parameters
    ----------
    entry : dict
        a single entry in the list read from disk earlier
    key : str
        key in a dict
    reweighted : bool
        boolean indicating whether the data is reweighted for prevalence
    di_func : str
        name of the distance or divergence function
    weighted : bool
        boolean indicating whether the confidence is weighted or unweighted
    scaled : bool
        boolean indicating whether the confidence is scaled or unscaled

    Returns
    -------
    bool
        True only if key is in entry and entry's di_func, weighted, reweighted,
        and scaled all match the input parameters
    """
    return (
        key in entry and entry['reweighted'] == reweighted
        and entry['di_func'] == di_func and entry['weighted'] == weighted
        and entry['scaled'] == scaled)


# Read all results stored in files in the current directory into a single list.
out = []
# Set the suffix of the files to read.
suffix = 'out'
for filename in glob('*.' + suffix):
    with open(filename, 'rb') as f:
        for d in pickle.load(f):
            out.append({'dataset': filename[:-(len(suffix) + 1)], **d})

# Create lists of all values taken by every key whose values are not floats
# (except for the key, "reweighted").
vals = {
    'dataset': [], 'ModelClass': [], 'scaled': [], 'weighted': [],
    'di_func': []}
for entry in out:
    for key in vals.keys():
        if entry[key] not in vals[key]:
            # The list does not yet include the value entry[key] -- append it.
            vals[key].append(entry[key])
print(f'vals = {vals}')

# Check that all datasets desired are present.
for dataset in [
        'Car Evaluation', 'Wine Quality', 'Energy Efficiency',
        'Travel Review Ratings']:
    message = 'Please run uci_ml_repo.py for the dataset "' + dataset + '."'
    assert dataset in vals['dataset'], message

# Set the output format for floats.
form = '{:.4f}'

# Write out tables.
filename = 'tables.tex'
with open(filename, 'w') as f:
    # Write out the copyright header.
    f.write('%\n')
    f.write('% Copyright (c) Meta Platforms, Inc. and affiliates.\n')
    f.write('%\n')
    f.write(
        '% This source code is licensed under the MIT license '
        + 'found in the LICENSE file\n')
    f.write('% in the root directory of this source tree.\n')
    f.write('%\n')
    # Loop through all discrepancy functions.
    for di_func in vals['di_func']:
        # Generate separate tables for P-vals and raw values of Kuiper metrics,
        # and for reweighted and not reweighted adjustments for prevalence.
        bools = [(False, False), (False, True), (True, False), (True, True)]
        for (pval, reweighted) in bools:
            key = 'p_kuiper' if pval else 'kuiper'
            # Write out the headers for the table.
            f.write('\n\n')
            f.write('\\begin{table}\n')
            f.write('\\begin{center}\n')
            f.write('\\begin{tabular}{cccccccc}\n')
            f.write(
                'Averaged & Re-scaled & Cars & Cars & Wines & Wines & ' +
                'Energy & Travel \\\\\n')
            f.write(
                'Confidence? & Confidence? & (Logistic) & (Ordinal) & ' +
                '(Logistic) & (Ordinal) & (OLS) & (OLS) \\\\\\hline\n')
            # Loop through scaled and unscaled confidences.
            for scaled in vals['scaled']:
                # Loop through weighted and unweighted confidences.
                for weighted in vals['weighted']:
                    # Write out the values of the loop variables.
                    if weighted:
                        f.write('yes & ')
                    else:
                        f.write('no & ')
                    if scaled:
                        f.write('yes & ')
                    else:
                        f.write('no & ')
                    # Search through all entries of out for each desired entry
                    # in the table. Looping through all entries in out again
                    # and again is unnecessarily inefficient, but is as simple
                    # as possible and executes nearly instantaneously, anyways.
                    args = [key, reweighted, di_func, weighted, scaled]
                    for entry in out:
                        if (
                                common(entry, *args)
                                and entry['dataset'] == 'Car Evaluation'
                                and entry['ModelClass'] == 'MNLogit'):
                            print(
                                form.format(abs(entry[key])),
                                file=f, end=' & ')
                    for entry in out:
                        if (
                                common(entry, *args)
                                and entry['dataset'] == 'Car Evaluation'
                                and entry['ModelClass'] == 'OrderedModel'):
                            print(
                                form.format(abs(entry[key])),
                                file=f, end=' & ')
                    for entry in out:
                        if (
                                common(entry, *args)
                                and entry['dataset'] == 'Wine Quality'
                                and entry['ModelClass'] == 'MNLogit'):
                            print(
                                form.format(abs(entry[key])),
                                file=f, end=' & ')
                    for entry in out:
                        if (
                                common(entry, *args)
                                and entry['dataset'] == 'Wine Quality'
                                and entry['ModelClass'] == 'OrderedModel'):
                            print(
                                form.format(abs(entry[key])),
                                file=f, end=' & ')
                    for entry in out:
                        if (
                                common(entry, *args)
                                and entry['dataset'] == 'Energy Efficiency'
                                and entry['ModelClass'] == 'OLS'):
                            print(
                                form.format(abs(entry[key])),
                                file=f, end=' & ')
                    for entry in out:
                        if (
                                common(entry, *args)
                                and entry['dataset'] == 'Travel Review Ratings'
                                and entry['ModelClass'] == 'OLS'):
                            print(
                                form.format(abs(entry[key])), file=f,
                                end=' \\\\\n' if weighted or scaled else '\n')
            # Write out the end of the tabular environment.
            f.write('\\end{tabular}\n')
            # Write out the caption.
            absvals = 'the distance function $d(R, Q) = |R - Q|$'
            squares = 'the divergence function $d(R, Q) = |R - Q|^2$'
            reweighting = ' with the re-weighting of '
            reweighting += r'Subsection~\ref{low-prevalence} '
            reweighting += 'for low prevalence of low similarities'
            if pval:
                f.write('\\caption{' + 'Kuiper P-values for ')
                f.write(absvals if di_func == 'absval' else squares)
                if reweighted:
                    f.write(reweighting)
                f.write('}\n')
                f.write('\\label{' + di_func + '_P')
                if reweighted:
                    f.write('_reweighted')
                f.write('}\n')
            else:
                f.write('\\caption{' + 'Kuiper metrics for ')
                f.write(absvals if di_func == 'absval' else squares)
                if reweighted:
                    f.write(reweighting)
                f.write('}\n')
                f.write('\\label{' + di_func)
                if reweighted:
                    f.write('_reweighted')
                f.write('}\n')
            # Write out the end of the center and table environments.
            f.write('\\end{center}\n')
            f.write('\\end{table}\n')
        # Make a table of prevalences, too.
        # Write out the headers for the table.
        f.write('\n\n')
        f.write('\\begin{table}\n')
        f.write('\\begin{center}\n')
        f.write('\\begin{tabular}{cccccc}\n')
        f.write('Cars & Cars & Wines & Wines & Energy & Travel \\\\\n')
        f.write(
            '(Logistic) & (Ordinal) & (Logistic) & (Ordinal) & (OLS) & ' +
            '(OLS) \\\\\\hline\n')
        # Loop through the desired datasets and write out their prevalences.
        for dataset in [
                'Car Evaluation', 'Wine Quality', 'Energy Efficiency',
                'Travel Review Ratings']:
            if dataset in ['Car Evaluation', 'Wine Quality']:
                models = ['MNLogit', 'OrderedModel']
            elif dataset in ['Energy Efficiency', 'Travel Review Ratings']:
                models = ['OLS']
            # Search through all entries of out for each desired entry
            # in the table. Looping through all entries in out again
            # and again is unnecessarily inefficient, but is as simple
            # as possible and executes nearly instantaneously, anyways.
            key = 'prevalence'
            reweighted = True
            # Choose some arbitrary, unique values for weighted and scaled,
            # since the prevalence is independent of them.
            weighted = True
            scaled = True
            args = [key, reweighted, di_func, weighted, scaled]
            for model in models:
                for entry in out:
                    if (
                            common(entry, *args)
                            and entry['dataset'] == dataset
                            and entry['ModelClass'] == model):
                        print(
                            form.format(abs(entry[key])), file=f,
                            end='\n' if dataset == 'Travel Review Ratings'
                            else ' & ')
        # Write out the end of the tabular environment.
        f.write('\\end{tabular}\n')
        # Write out the caption.
        absvals = 'the distance function $d(R, Q) = |R - Q|$'
        squares = 'the divergence function $d(R, Q) = |R - Q|^2$'
        f.write(
            '\\caption{Prevalence from' + r'~' + '(\\ref{prevalence}) ' +
            'of low similarities (that is to say, large differences) ' +
            'on the test set, with ')
        f.write(absvals if di_func == 'absval' else squares)
        f.write('}\n')
        f.write('\\label{prevalence_' + di_func + '}\n')
        # Write out the end of the center and table environments.
        f.write('\\end{center}\n')
        f.write('\\end{table}\n')
    # Make a table of accuracies, too.
    # Write out the headers for the table.
    f.write('\n\n')
    f.write('\\begin{table}\n')
    f.write('\\begin{center}\n')
    f.write('\\begin{tabular}{ccccccc}\n')
    f.write('& Cars & Cars & Wines & Wines & Energy & Travel \\\\\n')
    f.write(
        'Metric & (Logistic) & (Ordinal) & (Logistic) & (Ordinal) & (OLS) & ' +
        '(OLS) \\\\\\hline\n')
    f.write('root-mean-square error & ')
    # Loop through the desired datasets and write out their RMS errors.
    for dataset in [
            'Car Evaluation', 'Wine Quality', 'Energy Efficiency',
            'Travel Review Ratings']:
        if dataset in ['Car Evaluation', 'Wine Quality']:
            models = ['MNLogit', 'OrderedModel']
        elif dataset in ['Energy Efficiency', 'Travel Review Ratings']:
            models = ['OLS']
        for model in models:
            for entry in out:
                if (
                        entry['dataset'] == dataset
                        and entry['ModelClass'] == model and 'rmse' in entry):
                    print(
                        form.format(entry['rmse']), file=f,
                        end=' \\\\\n' if dataset == 'Travel Review Ratings'
                        else ' & ')
                    break
    # Loop through the datasets whose ratings were discrete (not continuous)
    # and write out their accuracies.
    f.write('exact top-1 accuracy & ')
    for dataset in ['Car Evaluation', 'Wine Quality']:
        for model in ['MNLogit', 'OrderedModel']:
            for entry in out:
                if (
                        entry['dataset'] == dataset
                        and entry['ModelClass'] == model
                        and 'accuracy' in entry):
                    print(
                        form.format(entry['accuracy']), file=f,
                        end='\n' if dataset == 'Wine Quality'
                        and model == 'OrderedModel' else ' & ')
                    break
    # Write out the end of the tabular environment.
    f.write('\\end{tabular}\n')
    # Write out the caption.
    f.write(
        '\\caption{Accuracies and errors on the test set (accuracy views ' +
        'nearby ratings as completely different; root-mean-square error ' +
        'is more meaningful)}\n')
    f.write('\\label{errors}\n')
    # Write out the end of the center and table environments.
    f.write('\\end{center}\n')
    f.write('\\end{table}\n')
