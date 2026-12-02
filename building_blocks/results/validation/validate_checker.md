| Circuit | Source | Textbook M(D) | general checker | extended checker | ms (general / extended) |
|---|---|---|---|---|---|
| Buck | Fig. 6.14(a) | D | D | D | 0.85 / 1.65 |
| Boost | Fig. 6.14(b) | 1/(1 - D) | -1/(D - 1) | -1/(D - 1) | 0.59 / 1.49 |
| Buck-boost | Fig. 6.14(c) | -D/(1 - D) | D/(D - 1) | D/(D - 1) | 0.78 / 1.41 |
| Noninverting buck-boost | Fig. 6.14(d) | D/(1 - D) | -D/(D - 1) | -D/(D - 1) | 0.59 / 1.11 |
| Ćuk | Fig. 6.14(e) | -D/(1 - D) | D/(D - 1) | D/(D - 1) | 0.87 / 2.24 |
| SEPIC | Fig. 6.14(f) | D/(1 - D) | -D/(D - 1) | -D/(D - 1) | 0.69 / 2.09 |
| Inverse SEPIC (Zeta) | Fig. 6.14(g) | D/(1 - D) | -D/(D - 1) | -D/(D - 1) | 0.67 / 1.64 |
| Buck² | Fig. 6.14(h) | D**2 | D**2 | D**2 | 0.65 / 1.68 |
| Bridge | Fig. 6.15(a) | 2*D - 1 | 2*D - 1 | 2*D - 1 | 0.59 / 1.7 |
| Current-fed bridge (grid without D = 0.5) | Fig. 6.15(b) | 1/(2*D - 1) | 1/(2*D - 1) | 1/(2*D - 1) | 1.5 / 1.81 |
| Watkins-Johnson | Fig. 6.15(c) | (2*D - 1)/D | (2*D - 1)/D | (2*D - 1)/D | 0.75 / 1.68 |
| Inverse Watkins-Johnson (grid without D = 0.5) | Fig. 6.15(d) | D/(2*D - 1) | D/(2*D - 1) | D/(2*D - 1) | 0.52 / 1.79 |
| 2:1 switched-capacitor | SC ladder cell | 1/2 | rejected: short circu | 1/2 | 0.13 / 1.59 |
| SC doubler | SC charge pump | 2 | rejected: short circu | 2 | 0.1 / 1.45 |
| 2:1 SC stage + buck | hybrid | D/2 | rejected: short circu | D/2 | 0.11 / 1.82 |
| HSCBC | S1,S3 during D; S2,S4 during 1−D | D/2 | rejected: short circu | D/2 | 0.11 / 4.04 |
