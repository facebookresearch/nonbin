#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This script flattens the directory structure of the LaTeX source and graphics
files, renaming all the figures with numbers rather than long filenames.
Outputs go in the subdirectory specified below by a string, "dir".

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

import os
import shutil


# Set the filename of the LaTeX input source in the current directory.
latex_in = 'paper.tex'
# Set the filename of the LaTeX output source in the subdirectory.
latex_out = 'paper.tex'
# Set the name of the subdirectory of the current directory.
dir = 'flattened'

# Build the full path to the LaTeX output source.
latex_out_path = dir + '/' + latex_out
# Create the subdirectory dir as needed.
try:
    os.mkdir(dir)
except FileExistsError:
    pass

# Set the filename of the BibTeX source in the current directory.
bibname = 'paper.bib'
# Copy the BibTeX source from the current directory to the subdirectory.
shutil.copy2(bibname, dir + '/' + bibname)

# Replace '\\input' in the LaTeX source with the specified file.
with open(latex_out_path + '.tmp', 'w') as f:
    with open(latex_in, 'r') as fin:
        for line in fin:
            init = line.find('\\input')
            if init < 0:
                # Write out the line unmodified.
                f.write(line)
            else:
                # Write out anything before '\\input'.
                if init > 0:
                    f.write(line[:init])
                # Extract the filename following '\\input'.
                infile = line[init + len('\\input') + 1:-2]
                if infile == '../nonbin/uci_ml_repo/tables.tex':
                    f.write('\n')
                # Insert a delimiter as a comment.
                f.write(
                    '% Appended here is the file from "../' + infile + '":\n')
                # Append the file named in infile.
                with open(infile, 'r') as fapp:
                    for newline in fapp:
                        if newline[0] != '%':
                            f.write(newline)
                if newline != '\n':
                    f.write('\n')
                if infile == '../nonbin/uci_ml_repo/tables.tex':
                    f.write('\n')
                # Insert another delimiter as a comment.
                f.write('% Here ends the file from "../' + infile + '".\n')

# Replace the remaining filename stems with numbers starting from 1.
n = 0
with open(latex_out_path, 'w') as f:
    with open(latex_out_path + '.tmp', 'r') as fin:
        # Set the first level subdirectories in which the figures reside.
        keys = [
            '../nonbin/helpsteer2/runs/helpsteer2_gpt_oss_120b'
            + '/figures/0_to_1000/openai_gpt-oss-120b',
            '../nonbin/helpsteer2/results/rating_confidence_distributions']
        for line in fin:
            for key in keys:
                init = line.find(key)
                if init >= 0:
                    break
            if init < 0:
                # Write out the line unmodified if all keys are absent.
                f.write(line)
            else:
                n += 1
                ext = '.pdf'
                last = line.find(ext, init)
                if last < 0:
                    # Set the output line to insert the file number.
                    last = line.find('}', init)
                    line2 = line[:init] + str(n) + line[last:]
                else:
                    # Set the output line to skip the .pdf file extension.
                    line2 = line[:init] + str(n) + line[(last + len(ext)):]
                # Build the filename of the figure in the current directory.
                original = line[init:last] + ext
                # Build the path to the figure in the subdirectory.
                filepath = dir + '/' + str(n) + ext
                print('')
                print('TeX in over TeX out:\n' + line[:-1])
                print(line2[:-1])
                print('copy from ' + original)
                print('copy into ' + filepath)
                # Write out the modified line of LaTeX source.
                f.write(line2)
                # Copy the figure file.
                shutil.copy2(original, filepath)
    os.remove(latex_out_path + '.tmp')
    print()
