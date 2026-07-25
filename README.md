# Region-Aware vs. Demographic-Blind Symptom Diagnosis

A disagreement-gated ensemble for symptom-to-diagnosis prediction. Two classifiers are trained on the same data — one that clusters patients by region, gender, and age before predicting, and one that never sees demographics at all — and the system only commits to a diagnosis when both agree. When they disagree, it says so and recommends a doctor, rather than silently returning whichever prediction happens to be more confident.

## Why

Recent work on fairness in LLM-generated medical advice (Lu et al., *"Toward fair medical advice: Addressing and mitigating bias in large language model-based healthcare applications,"* Artificial Intelligence in Medicine, 2025) shows that generative models can give demographically different patients different advice — in tone, assertiveness, and diagnostic content — even when the underlying symptoms are identical. Their fix works on generated text: measure and correct bias after a response is produced, via fine-tuning and fairness-aware prompting.

This project asks a narrower question for a non-generative classifier instead: can demographic-conditioning risk be caught **before** a prediction is ever shown, rather than audited after the fact across many responses? The idea: train a demographic-aware model and a demographic-blind model on the same data, and treat their disagreement on a single query as the signal to abstain.

## How it was built

### 1. Generate the data with Synthea

Patient records were generated with [Synthea](https://github.com/synthetichealth/synthea), an open-source synthetic patient simulator, across five U.S. states — California, Texas, New York, Florida, and Ohio — used here as a stand-in for "Region" (Synthea's demographic modules are U.S. Census–based, so this is an honest substitution rather than a true global region signal). Running Synthea per state and merging its `patients.csv` (for `Gender`, `State`) with `symptoms.csv` (for `Age`, `Pathology`, and the semicolon-separated `Symptoms` field) produced `final_patient_dataset.csv` — **349,300 raw encounter rows**.

### 2. Load and clean

Most of those 349,300 rows are administrative or social-context encounters (e.g. medication-review reminders) with no actual symptom string, so they carry no diagnostic signal. Filtering to rows with a non-empty `Symptoms` field and dropping duplicates left **15,244 real symptom-bearing encounters**.

### 3. Parse the `Symptoms` field

Each entry is formatted `SymptomName:severity:flag;SymptomName:severity:flag;...`. This gets parsed into a `{symptom_name: severity}` dictionary per row, normalizing names (lowercase, stripped) and keeping the 0–100 severity score rather than collapsing it to a flat yes/no flag — this severity value later becomes each symptom's per-feature weight, instead of treating a mild and a severe presentation of the same symptom identically.

### 4. Drop pathology classes with too few samples

Some pathologies had only 1–4 total examples in the corpus — not enough to honestly train or evaluate on. 10 such classes (25 rows total) were excluded. Anything that would match one of these rare patterns at inference time simply won't get a confident match from either model and falls through to the "consult a doctor" response anyway, which is the correct behavior for a condition the models have effectively no data on. This leaves **15,219 rows across 70 pathology classes**.

### 5. Build the symptom feature matrix

A `MultiLabelBinarizer`-style multi-hot matrix is built over all unique symptom names, but instead of 0/1 flags, each cell holds the symptom's severity (scaled to 0–1) — a **102-symptom × 15,219-row** severity-weighted feature matrix.

### 6. Encode the demographics

- **Region** → one-hot over the 5 states.
- **Gender** → binary.
- **Age** → standardized (z-scored).

### 7. Model A — weighted clustering on Region > Gender > Age

A demographic-only feature space is built by scaling the encoded Region, Gender, and Age blocks by fixed weights (3.0, 2.0, 1.0 respectively) before running `k`-means, so Region dominates the clustering distance, Gender matters somewhat less, and Age least. The number of clusters was chosen by sweeping `k` and checking silhouette score:

| k | Silhouette | Smallest cluster |
|---|---|---|
| 5 | 0.621 | 2861 |
| 8 | 0.560 | 1378 |
| 10 | 0.538 | 1378 |
| 12 | 0.562 | 741 |
| **15** | **0.570** | **543** |
| 20 | 0.606 | 516 |

`k=5` scores higher but is a degenerate solution here — at that low a `k`, the 3:2:1 weighting collapses the partition to almost exactly one cluster per region, with no real gender/age separation inside each region. **`k=15`** was chosen as the practical middle ground: a solid silhouette score while every cluster stays large enough to train its own classifier on.

### 8. Train/test split

An 80/20 split, stratified by pathology label, so rare classes are represented proportionally in both sets.

### 9. Model B — the demographic-blind baseline

A single `RandomForestClassifier` (300 trees, balanced class weights) trained on the symptom matrix alone. Region, Gender, and Age are never passed to it — not down-weighted, never seen — so it cannot tie a diagnosis to a demographic group by construction. This is the bias-detection control the whole project is built around.

### 10. Model A — per-cluster classifiers

Each of the 15 clusters gets its own `RandomForestClassifier` (300 trees, balanced) trained only on that cluster's rows. A cluster below 60 training rows would fall back to a pooled classifier instead of overfitting on a handful of examples — in the realized `k=15` split every cluster had between 439 and 1291 training rows, so no cluster actually needed the fallback.

### 11. The ensemble decision layer

For a new query:
1. Match the input symptoms against known vocabulary — if fewer than half are recognized, refuse immediately.
2. Assign the query to a demographic cluster → get Model A's top prediction + confidence.
3. Get Model B's top prediction + confidence (no demographics involved).
4. **Agree + both above the 0.40 confidence threshold** → report the diagnosis. **Agree but low-confidence** → report it as a weak lead, still recommend a doctor. **Disagree** → refuse outright, and say so because the two models disagree — not because the case looks severe.

## Results

| Metric | Value |
|---|---|
| Rows used for training/eval | 15,219 (70 pathology classes) |
| Clusters (`k`) | 15 |
| **Model A** test accuracy | **77.6%** |
| **Model B** test accuracy | **76.1%** |

The two models' close accuracy is itself informative: it suggests this particular synthetic corpus doesn't encode a strong demographic-diagnosis relationship, so the disagreement gate isn't fighting two wildly different models — a useful, if modest, result rather than a design failure. Worked examples in the notebook show all three outcomes in practice: a full symptom profile where both models agree (diagnosis reported), a sparser variant where they disagree (refused), and a gibberish-symptom input caught by the vocabulary-recognition gate before either model runs.

## Repo structure

```
.
├── adversarial_health_diagnosis.ipynb   # full pipeline: steps 2-11 above
├── final_patient_dataset.csv            # raw Synthea export used as the data source
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Open `adversarial_health_diagnosis.ipynb` and run top to bottom — `DATA_PATH` at the top points at `final_patient_dataset.csv` in this repo, so no data regeneration is needed to reproduce the results above. To generate a fresh dataset instead (e.g. different states or population sizes), see [Synthea's wiki](https://github.com/synthetichealth/synthea/wiki) for build/run instructions, then export `patients.csv` + `symptoms.csv` and merge them into the same `State/Gender/Age/Pathology/Symptoms` shape.

## Limitations

- The corpus is entirely synthetic (Synthea's disease-progression modules), so the near-parity between Model A and Model B reflects Synthea's own demographic neutrality — it shouldn't be read as evidence that real clinical data shows an equally small demographic effect.
- Bias detection here is currently qualitative (accuracy comparison + worked examples), not a distributional metric computed across matched demographic pairs. Adapting a Diagnostic-Recommendation-Divergence-style metric — holding symptoms fixed, varying only demographics, measuring how often the prediction changes — is a natural next step.
- Region is approximated as U.S. state, since Synthea's built-in demographic distributions are U.S. Census–based.

## References

- J. Walonoski et al., "Synthea: An approach, method, and software mechanism for generating synthetic patients and the synthetic electronic health care record," *J. Am. Med. Inform. Assoc.*, 25(3), 2018.
- H. Lu et al., "Toward fair medical advice: Addressing and mitigating bias in large language model-based healthcare applications," *Artificial Intelligence in Medicine*, 168, 2025.

## License

MIT — see [LICENSE](LICENSE).
