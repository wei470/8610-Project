# Building Energy Prediction with Gaussian RBF-KAN and MLP

This project predicts two simulated building loads, heating and cooling, from the UCI Energy Efficiency dataset. The KAN variant represents each connection with 11 weighted Gaussian radial basis functions. The centers range from −2.5 to 2.5 in steps of 0.5. The Gaussian scale is 0.5.

## Current presentation files

Open `Presentation_English.pptx` for the current slide deck and speaker notes. The separate scripts are `Presenter_A_Script.docx`, `Presenter_B_Script.docx`, and `Presenter_C_Script.docx`. Keep `gaussian-edge-animation.html` beside the deck to open the interactive demo from PowerPoint. `KAN_Hidden_Node_Formula.docx` contains the KAN formulas.

`Energy_KAN_MLP.ipynb` runs both main model experiments and the supplementary L2 comparison using `ENB2012_data.xlsx`. Keep them in the same folder and select **Restart Kernel and Run All** in Jupyter.

## Project files

| File | Contents |
|---|---|
| `Energy_KAN.ipynb` | Gaussian RBF-KAN training, evaluation, and a worked example that reconstructs one learned connection. |
| `Energy_MLP.ipynb` | MLP training and evaluation with the same data splits. |
| `Energy_No_Input_Standardization.ipynb` | Evaluates both models with and without standardizing the six numeric inputs. |
| `ENB2012_data.xlsx` | Original UCI Energy Efficiency dataset. |
| `KAN_Preprocessed_16_Inputs.xlsx` and `MLP_Preprocessed_16_Inputs.xlsx` | The 16 model inputs for both test protocols, in the original workbook's row order. |
| `compare_results.py` | Combines both models’ outputs and draws the comparison figures. |
| `results/` | Configuration trials, per-run scores, predictions, and plots. `results/kan/` and `results/mlp/` hold the separate outputs. |
| `gaussian-edge-animation.html` | Offline demo that adds learned Gaussian terms one at a time. |
| `Presentation_中文版.pptx` | Chinese presentation with validation MSE curves, early-stopping examples, and a four-panel test prediction comparison. |
| `Presentation.pptx` | 18 slides with speaker notes, input examples on slides 7 and 8, and a link to the demo on slide 10. |

## Experimental splits

Random rows use 538 training, 115 validation, and 115 test records. The held-out shape split uses 8 training shapes (512 records), 2 validation shapes (128), and 2 test shapes (128). Both models use the same assignments. The split, tuning and final training all use seed 8610. Each selected model configuration is evaluated once. The grouped test shapes are 1 and 9, and the validation shapes are 4 and 5.

The standalone notebooks, old slide decks, `Report.tex`, and the LaTeX tables under `results/` are retained from earlier revisions. The combined notebook, current English presentation and CSV outputs document the fixed-seed experiment.

## Reproduce the experiments

In a Python 3.12 environment, open a terminal in the project folder and run:

```sh
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open `Energy_KAN_MLP.ipynb` and select **Restart Kernel and Run All Cells**. Then run `python compare_results.py` to regenerate the comparison files in `results/`. Training times vary by machine and background activity.

## Presentation plan

December 8, 2026, at 8:30 a.m. The slide numbers below follow the PowerPoint thumbnail pane, including hidden detail pages.

| Presenter | Slides | Topics | Speaking and demo time |
|---|---|---|---:|
| A | 01–08 | Opening, introduction, dataset and input preparation | 7:10 |
| B | 09–11 and 23–27 | Gaussian KAN and interactive demo, then efficiency, discussion, conclusion and Q&A | 6:10 |
| C | 12–22 | MLP architecture, training and evaluation, main results and the L2 comparison | 8:55 |

The handoff order is A → B → C → B. The talk is planned for about 23 minutes including handoffs. Presenter B moderates the five-minute group Q&A.

## Sources

- Tsanas and Xifara (2012). [Energy Efficiency](https://doi.org/10.24432/C51307), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Liu et al. [KAN: Kolmogorov–Arnold Networks](https://arxiv.org/abs/2404.19756).
- Li (2024). [Kolmogorov-Arnold Networks are Radial Basis Function Networks](https://arxiv.org/abs/2405.06721).
