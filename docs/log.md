# Build log

- Data: loaded 1,303 raw rows; removed 30 blank rows and 29 exact duplicates.
- Finding: the raw file contains impossible values (35.6 inch screen, 0.0002 kg weight, 1 GB RAM on an i5 Windows laptop). Wrote range and consistency rules that never look at the price.
- Check: compared the flagged values with an older public copy. 26 of 26 known errors caught, no false alarms.
- Finding: the dataset has no condition or age column. Kept the used-price step separate and labelled its rates as assumptions.
- Finding: the same laptop repeats with other RAM and storage options. Moved from a random split to a family split. See `docs/adr/001-split-by-laptop-family.md`.
- Models: compared 11 default models, tuned SVR, Random Forest and XGBoost, and tested a blend. Tuned XGBoost had the lowest cross-validation MAE.
- Fix: the first neural network settings trained poorly on about 1,000 rows. Switched to one hidden layer of 32 neurons with the `lbfgs` solver.
- Explanation: SHAP and permutation importance both rank the processor first.
- Segments: dropped k = 4 because it had a weak silhouette score. Used k = 3.
- Dashboard: rebuilt the first four-tab version as six pages with a deal check, comparison, budget search and CSV pricing.
- Compatibility: pinned library versions and ran the 40 tests on Python 3.13 and 3.14.
