# PR — Preference Relaxation

**Hamza AI Lab** · Mohamed Hamza Ibrahim

## Overview & Abstract

[Exploiting Determinism to Scale Relational Inference](https://ojs.aaai.org/index.php/AAAI/article/view/9800), published in *Proceedings of the Twenty-Ninth AAAI Conference on Artificial Intelligence*, 1756–1762 (2015), introduces Preference Relaxation (PR) for Markov logic networks.

**Abstract**

A relational model can generate a large ground network even when mandatory rules already determine many of the answers. Preference Relaxation first sets aside weighted preferences and performs inference using only the hard constraints. It uses high-confidence estimates to extend the evidence, restores the preferences and solves the reduced problem. The final answer combines the original estimates for filtered queries with the second-stage estimates for the remaining queries.

This Python reconstruction implements propositional and lazy MC-SAT variants, belief propagation and an exact solver for small models. The dashboard separates published measurements from live synthetic inference. The original Alchemy extension, model files and data splits are unavailable. See [reproducibility notes](docs/REPRODUCIBILITY.md) for the algorithmic substitutions and limits.

## Experimental Results & Key Figures

| Published figure | Experiment and main published finding |
| --- | --- |
| **Figure 1** [![Published Figure 1](data/published_figure1.png)](data/published_figure1.png) | **Belief propagation.** The example shows how relaxing soft factors allows the hard constraints to fix variable C. Reintroducing the preferences leaves a smaller graph for the second stage. |
| **Figure 2** [![Published Figure 2](data/published_figure2.png)](data/published_figure2.png) | **Scaling with object count.** The paper compares MC-SAT and lazy MC-SAT with PR at two thresholds across Yeast, UW-CSE and Cora. The authors report larger gains as determinism increases. The upper-right panel has a memory label despite the time caption. |

**Table 1.** For 200 Yeast objects with 25% hard clauses, total construction and inference time fell from 780.08 to 224.65 minutes at γ = 0.01. This gives a 3.47× speedup, with CLL changing from −0.0353 to −0.0365. [All 18 published comparisons](data/table1.csv) are transcribed from page 1761. The [synthetic results](reference_results/summary.csv) come from separate software checks.

## Running the Dashboard

The interactive PR dashboard runs locally in a web browser. Install [Python 3.12](https://www.python.org/downloads/) and download or clone the repository.

~~~bash
git clone https://github.com/HamzaAILab/Preference-Relaxation.git
cd Preference-Relaxation
~~~

**Windows (PowerShell)**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dashboard.py
~~~

**Linux or macOS**

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dashboard.py
~~~

The dashboard opens on the published Yeast comparison. Choose a dataset, hard-clause percentage and threshold, then select **Run**. Switch to **Live · synthetic model** to compute query probabilities. Keep the terminal open and press **Ctrl+C** to stop the server.

See [DASHBOARD.md](DASHBOARD.md) and the [Windows and VS Code guide](docs/PR_VSCode_Guide.docx) for more details.

## Tests and experiments

Run the following commands from the repository root with the virtual environment active. On Windows you can replace `python` with `.\.venv\Scripts\python.exe`.

~~~bash
python -m unittest -v
python -m src.train --out results/local --isolated
python -m src.evaluate results/local
~~~

The demonstration runs 336 synthetic conditions. To inspect the full 2,040-condition paper schedule without launching it, run `python -m src.train --plan`. See the [blueprint](BLUEPRINT.md) for equations and experimental settings.

## How to Cite

~~~bibtex
@inproceedings{ibrahim2015exploiting,
  title     = {Exploiting Determinism to Scale Relational Inference},
  author    = {Ibrahim, Mohamed-Hamza and Pal, Christopher and Pesant, Gilles},
  booktitle = {Proceedings of the Twenty-Ninth AAAI Conference on Artificial Intelligence},
  pages     = {1756--1762},
  year      = {2015},
  url       = {https://ojs.aaai.org/index.php/AAAI/article/view/9800}
}
~~~
