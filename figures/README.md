# Neuroinformatics manuscript figures

Run from `figures/` in a clean working copy. The final PDFs were produced with two
Matplotlib versions. Use separate environments to preserve the original rendering.
The requirements file selects versions by Python interpreter. On Windows,
replace python3.11 and python3.15 with py -3.11 and py -3.15 respectively.
The scripts use the Agg backend and Matplotlib's bundled DejaVu Sans font.

## Figure 1

    python3.11 -m venv .venv1
    .venv1/bin/python -m pip install -r requirements.txt
    .venv1/bin/python generate_figure1.py

## Figures 2–5

    python3.15 -m venv .venv2
    .venv2/bin/python -m pip install -r requirements.txt
    .venv2/bin/python generate_figure2.py
    .venv2/bin/python generate_result_figures.py

On Windows use .venv1/Scripts/python.exe and .venv2/Scripts/python.exe in place of the bin/python paths.

Outputs go to figures/ beside the scripts. Rerunning replaces matching files.

| Figure | Script | Output stem | Formats |
| --- | --- | --- | --- |
| 1 | generate_figure1.py | fig1_adni_workflow | PDF |
| 2 | generate_figure2.py | fig2_experimental_design | PDF, SVG, PNG |
| 3 | generate_result_figures.py | fig3_modality_order_sensitivity | PDF, PNG |
| 4 | generate_result_figures.py | fig4_explanation_reproducibility_baselines | PDF, PNG |
| 5 | generate_result_figures.py | fig5_stability_behavioral_agreement | PDF, PNG |

Figures 1 and 2 are self-contained schematics. Figure 1 shows the reference-order
validation macro-AUC criterion used for all six architectures in the four-seed study.

Figures 3–5 use 46 aggregate plot records in figure_source_values.csv.
Figure and panel identifiers follow the final manuscript. Model codes match Table 2.
Means and available seed standard deviations retain their archived precision.
Blank seed_sd entries indicate an unavailable value. Figure 3a uses the locked test
partition. Figure 3b and Figures 4–5 use exploratory validation.

The scripts redraw figures from existing values. They do not train models or
recompute analyses. No participant-level inputs or external project files are needed.
