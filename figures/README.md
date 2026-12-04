# Figure 1 reproducibility

Figure 1a plots the outward-rounded maximin power losses from
Certificates B.1--B.5. Figure 1b compares the power bounds for the
composite alternative with the maximum-test benchmark from Certificate
B.6. The plotting script checks the SHA-256 of `Certificate_Values.tex`
and uses rational arithmetic to round the exact composite power bounds.

The PDF, EPS, and SVG were generated with Matplotlib 3.10.7 and FontTools
4.60.1 using Arial. Install the reference plotting dependencies with

    python -m pip install matplotlib==3.10.7 fonttools==4.60.1

Use the same Arial font files for byte-for-byte PDF reproduction. The
SVG preserves vector shapes and text. The PDF and EPS embed the fonts.

For a verification copy of the reproduction supplement, run

~~~text
python figures/make_figure_1.py --output figures
~~~

`Figure_1_Data.json` records the macro names and exact plotted decimal
strings for both panels.
