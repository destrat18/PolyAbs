#!/usr/bin/env python3
"""Generate a LaTeX file listing benchmark programs (4 per page).

Usage: generate_appendix.py -b benchmarks -o appendix_programs.tex
"""
import argparse
import datetime
import os


def find_program_txts(bench_dir):
    entries = sorted(os.listdir(bench_dir))
    programs = []
    # If bench_dir contains .txt files directly, include them
    txts = [f for f in entries if f.endswith(".txt")]
    if txts:
        for t in sorted(txts):
            programs.append((os.path.splitext(t)[0], os.path.join(bench_dir, t)))
        return programs

    # Otherwise consider subdirectories as programs
    for e in entries:
        full = os.path.join(bench_dir, e)
        if not os.path.isdir(full):
            continue
        txt_files = [f for f in sorted(os.listdir(full)) if f.endswith(".txt")]
        if not txt_files:
            continue
        programs.append((e, os.path.join(full, txt_files[0])))
    return programs


def render_latex(programs, out_path, title="Appendix: Benchmark Programs"):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = (
        r"""
\documentclass[10pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{courier}
\usepackage{listings}
\usepackage{xcolor}
\lstset{
  basicstyle=\ttfamily\small,
  breaklines=true,
  numbers=left,
  numberstyle=\tiny,
  frame=single,
  backgroundcolor=\color{white},
  showstringspaces=false,
}
\begin{document}
\section*{"""
        + title
        + """}
\noindent Generated: """
        + now
        + """\par
\vspace{6pt}
"""
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header)
        per_page = 4
        for i, (name, path) in enumerate(programs):
            f.write("\\noindent\\textbf{Program: %s}\\par\n" % name)
            f.write("\\vspace{4pt}\n")
            f.write("\\begin{lstlisting}\n")
            try:
                with open(path, "r", encoding="utf-8") as pf:
                    content = pf.read()
            except Exception as e:
                content = f"// Failed to read file: {e}\n"
            f.write(content)
            if not content.endswith("\n"):
                f.write("\n")
            f.write("\\end{lstlisting}\n")
            f.write("\\vspace{10pt}\n")
            # 4 per page
            if (i + 1) % per_page == 0 and i + 1 < len(programs):
                f.write("\\clearpage\n")

        f.write("\\end{document}\n")


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate LaTeX appendix of benchmark programs"
    )
    p.add_argument(
        "-b", "--benchmark_dir", required=True, help="Path to benchmark directory"
    )
    p.add_argument(
        "-o", "--output", default="appendix_programs.tex", help="Output .tex file"
    )
    return p.parse_args()


def main():
    args = parse_args()
    bench = args.benchmark_dir
    if not os.path.exists(bench):
        print(f"Benchmark path '{bench}' does not exist")
        return
    programs = find_program_txts(bench)
    if not programs:
        print(f"No program .txt files found under {bench}")
        return
    print(f"Found {len(programs)} programs, writing {args.output}")
    render_latex(programs, args.output)


if __name__ == "__main__":
    main()
