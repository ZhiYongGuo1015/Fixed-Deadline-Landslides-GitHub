# Fixed-Deadline Optical Landslide Mapping

Data and results for *Fixed-Deadline Optical Landslide Mapping: Effects of Image-Pair Selection on Coverage and Detection* by Zhiyong Guo, Chaolin Zhang and Jiqiu Deng.

| Directory | Contents |
| --- | --- |
| `data/` | Event dates, WGS84 footprints for 2,774 patches, seven-event patch coverage, scene IDs, Italian acquisition dates and spectral histograms |
| `results/coverage/` | Deadline and screening comparisons, support changes, catalogue replay and five selection rules |
| `results/detection/` | Calibration, native and swapped pairs, spatial intervals, recall attribution and temporal ablations |
| `results/italy/` | Crossed pre/post dates, NDVI and NBR changes, seven deadlines and threshold budgets |
| `results/transfer/` | Pooled and Siamese models on Palu and Puerto Rico, plus the Italian five-rule replay |

Source imagery and inventories: [Sen12Landslides, fixed revision](https://huggingface.co/datasets/paulhoehn/Sen12Landslides/tree/311f426d0e2fa9b532772fbee0641e2f9db6da00). Additional [Sentinel-2 L2A](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) scene IDs are in `data/catalogue_scenes.csv`. Join footprints by `event` and `patch`. Deadlines count days after the event ends.

- Rates and AP are fractions unless marked `_pct` (percent) or `_pp` (percentage points). Average seeds 42, 137 and 2026 within each event. The six-event audit excludes Italy, Palu and Puerto Rico.
- Early/E denotes the closest eligible pair. Best/maximum/M denotes maximum joint valid area. In EE, ME, EM and MM the first letter sets the pre-event date. Composite combines coverage, timing and pre-event stability.
- Pairwise AP uses the common pixels of the two policies. In `results/transfer/policy_scores.csv`, compare `ap_pairwise` with `native_maximum_ap_pairwise` **within the same row**. For Table 11, average the two `native_maximum_minus_rule_ap_*` columns over seeds where `train_rule` and `test_rule` are `earliest`. `ap_five` uses pixels valid under all five rules. `source_transfer` uses Hiroshima thresholds and `test_rank_diagnostic` matches the background budget within each test event.
- The NumPy histogram axes are window, subset, metric, spatial block, method, class (background, inventory) and bin. Labels and bin edges are in the archive.
