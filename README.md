# Online Resource 2 for Metrika

**Signal-axis variance uncertainty forces strict power loss in monotone sparse Gaussian testing**

Rui Cao, Xunbing Gong, Shuhan Yang, Lingjun Yao, Ruixiang Mei, Yitao Wu,
Zongpei He, Teng Qi, and Zhi Chen

Correspondence goes to Zhi Chen (primary) at zhichen1@link.cuhk.edu.cn
and Teng Qi (co-corresponding) at tengqi@link.cuhk.edu.cn.
Both are at the Warshel Institute for Computational Biology, School of
Medicine, The Chinese University of Hong Kong, Shenzhen 518172, China.

The `certificates` directory contains the Gaussian model inputs,
witnesses, exact records, and verification code for Certificates B.1--B.5.
Software requirements and certificate locations are listed in
`certificates/README.md`.

From this directory, the main verification is

    python -B certificates/verify_all.py

Use --arb for the independent Arb probability checks after installing the
dependencies specified in certificates/README.md. Keep assertions enabled.

Certificate B.6 uses the rational rejection array, exact records, and
verification code in `composite`. Run the following command
from this directory.

    python -B composite/verify.py

The B.6 verifier uses NumPy 2.3.3 for integer arrays and Python 3.13.7
for rational arithmetic. It compares the recomputed records to the
bundled files and includes the maximum-test benchmark.

Figure 1 uses the same outward-rounded values. The `figures` directory
contains its source and data. Install Matplotlib 3.10.7 and FontTools
4.60.1 as described in the figure README and use Arial. Regenerate the
vector files with

    python -B figures/make_figure_1.py --output figures

## Versioned archive

Download the frozen Online Resource 2 archive from the [v1.0.0 release](https://github.com/1209433622cz-maker/monotone-gaussian-testing/releases/tag/v1.0.0). The release includes the exact ESM_2.zip and its SHA-256 checksum.
