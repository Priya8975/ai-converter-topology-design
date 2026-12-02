# AI-Assisted Topology Design of DC-DC Power Converters

Code, results, slides and reading list for the M.S. thesis

> Priyanka Pradip More, *AI-Assisted Topology Design of DC-DC Power Converters: From LLM-Guided Evolution to
> Building-Block Synthesis with Reinforcement Learning*, Stony Brook University, December 2026.

## Contents

| Folder | What it holds | Thesis chapters |
|---|---|---|
| `building_blocks/` | Physics checker for converters built from loose parts, the reinforcement-learning search, the exhaustive enumeration, the LTspice stage, and the saved results of every reported run | 6 and 7, Appendix C |
| `llm_mobo/` | The Topology-Performance Table module of the LLM-guided design framework | 4 |
| `slides/` | Slide decks (PDF) | 3 and 6 |
| `READING_LIST.md` | The literature the thesis builds on, by topic | 2, 3, 6 |
| `thesis/Thesis.pdf` | The thesis | all |

## Requirements

Python 3.10 or later with the packages in `requirements.txt`. The simulation stage also needs
[LTspice](https://www.analog.com/ltspice); set the environment variable `LTSPICE_EXE` to its executable if it is not in
the default macOS location.

```
pip install -r requirements.txt
cd building_blocks
python validate_checker.py          # the two checkers on sixteen converters with known conversion ratios
```

Each folder has its own README with the commands that reproduce the tables and figures of the thesis.
