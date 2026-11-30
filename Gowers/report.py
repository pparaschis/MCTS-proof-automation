"""Readable CS certificates. TeX/PDF output needs only optional pdflatex."""
from pathlib import Path
import shutil
import subprocess


def write_report(result, p, path, make_pdf):
    path = Path(path)
    trace = result['trace']
    states = [result['initial']] + [after for _, _, _, after in trace]
    lines = [
        'Cauchy--Schwarz proof search over F_%s' % p,
        'Status: ' + result['status'],
        'Target: ||%s||_{U^%s}^(%s)' % (result['target'], result['order'], result['desired']),
        'Achieved exponent: ' + str(result['exponent']),
        'All coefficient rows are modulo %s.' % p, '',
    ]
    for i, state in enumerate(states):
        lines += ['A%d: %d factors, %d variables, outer power %s' % (
            i, len(state.factors), len(state.factors[0].row), state.power)]
        lines += ['  %2d  %-5s %-4s %s' % (j, f.label,
                   'bar' if f.conjugate else '', f.row)
                  for j, f in enumerate(state.factors)]
        if i < len(trace):
            _, move, dropped, _ = trace[i]
            lines += ['  CS: hold fixed rows %s' % (move.fixed,),
                      '  Erase factors %s' % (dropped,), '']
    path.with_suffix('.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('Proof record:', path.with_suffix('.txt'))

    def math_label(label):
        if label.startswith('f') and label[1:].isdigit():
            return 'f_{%s}' % label[1:]
        return r'\mathrm{%s}' % label.replace('_', r'\_')

    tex = [r'\documentclass[11pt,a4paper]{article}',
           r'\usepackage[T1]{fontenc}',
           r'\usepackage{lmodern,amsmath,amssymb,longtable,geometry}',
           r'\geometry{margin=27mm}',r'\begin{document}',
           r'\section*{Cauchy--Schwarz search certificate}',
           r'Status: \texttt{%s}. Target: $\|%s\|_{U^{%d}}^{%s}$.' % (
               result['status'], math_label(result['target']),
               result['order'], result['desired']),
           r'Every CS move is checked by exact arithmetic over $\mathbb F_{%d}$.' % p]
    for i, state in enumerate(states):
        tex += [r'\subsection*{Average $A_{%d}$}' % i,
                r'Factors: $%d$. Variables: $%d$. Outer power: $%s$.' % (
                    len(state.factors), len(state.factors[0].row), state.power),
                r'\begin{longtable}{rll}',
                r'\textbf{Index} & \textbf{Factor} & \textbf{Coefficient row}\\\hline']
        for j, f in enumerate(state.factors):
            row = '(' + ','.join(str((x + p//2) % p - p//2) for x in f.row) + ')'
            label = math_label(f.label)
            factor = r'\overline{%s}' % label if f.conjugate else label
            tex.append(r'$%d$ & $%s$ & $%s$\\' % (j, factor, row))
        tex.append(r'\end{longtable}')
        if i < len(trace):
            _, move, dropped, _ = trace[i]
            matrix = (r'\begin{pmatrix}' + r'\\'.join(
                ' & '.join(str(v) for v in row) for row in move.fixed)
                + r'\end{pmatrix}')
            indices = r'\{' + ','.join(str(k) for k in dropped) + r'\}'
            tex += [r'\noindent Hold the rows of $M_%d$ fixed and discard $I_%d$:' % (i,i),
                    r'\[M_%d=%s,\qquad I_%d=%s.\]' % (i, matrix,i,indices)]
    tex.append(r'\end{document}')
    texfile = path.with_suffix('.tex')
    texfile.write_text('\n'.join(tex), encoding='utf-8')
    print('LaTeX proof:', texfile)
    if make_pdf and shutil.which('pdflatex'):
        cmd = ['pdflatex','-interaction=nonstopmode','-halt-on-error',
               '-output-directory',str(path.parent),str(texfile)]
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode == 0:
            print('Proof PDF:', path.with_suffix('.pdf'))
        else:
            print('PDF unavailable; text and LaTeX records are still saved.')
