# Attribution for Vendored CR-Miner Code

- **Directory**: `vendor/Change_Rules/`
- **Upstream repository**: https://github.com/nishtthasharma/Change_Rules
- **Pinned commit**: `e505271b213b774236fafb5187617ad1c36aa726` (2026-06-05)
- **Authors**: Nishttha Sharma and Fei Chiang, Dept. of Computing and Software, McMaster University
- **Paper**: *"Data Profiling for Change Rules"*, DAWAK 2026 — https://arxiv.org/abs/2606.07860

## License & Modification Status

The upstream repository does not include a `LICENSE` file. All files copied into
`vendor/Change_Rules/` are **unmodified** and are **excluded** from the MIT License
covering the rest of `change-audit`. All rights remain with the original authors.

To keep this repository small, the following upstream artifacts were omitted:
- `src/__pycache__/` (bytecode files)
- `Data_Profiling_for_Change_Rules.pdf` (available directly on arXiv)
- Large additional CSVs under `datasets/Employment/`, `datasets/PatientLabs/`,
  `datasets/Weather/`, and `datasets/employment.csv` (only `datasets/patients.csv`
  is included for reproduction tests)

Any NaN-handling and rule-checking extensions live outside `vendor/` inside `change_audit/`.
