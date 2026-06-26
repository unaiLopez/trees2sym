# 🌳 Tree2Equation

Tree2Equation is a research prototype for turning trained LightGBM regression trees into human-readable equations. It has two complementary goals:

1. Extract the exact piecewise-constant equation represented by a LightGBM booster.
2. Distill that tree teacher into compact symbolic candidates such as `m*a`, `I*R`, or `q1*q2/r**2` when the tree behavior supports that structure.

The important distinction is that a boosted tree and a physical equation are not the same object. A LightGBM model is a sum of region-specific constants, while a physical law is often smooth, continuous, and low-dimensional. Tree2Equation therefore reports both the exact tree expression and a separate symbolic approximation, with metrics that make the gap visible.

## 🎯 Why This Exists

Gradient-boosted trees are strong predictive models, but their native representation is difficult to read:

```text
if x0 <= 17.3 and x1 > -0.42 then add 8.91
if x0 > 17.3 and x1 <= 0.13 then add -4.12
...
```

For scientific or engineering data, we often want a much smaller expression:

```text
F = m*a
V = I*R
E = 0.5*m*v**2
```

Tree2Equation bridges those two views. It treats the trained tree model as the teacher, extracts the exact tree equation for fidelity, and then searches for a compact symbolic formula that approximates the teacher over the sampled domain.

## 🧠 Core Idea

Given training data `(X, y)`, the framework trains a LightGBM regressor:

```text
f_tree = LightGBM.fit(X, y)
```

The exact extracted equation has this form:

```text
f_tree(x) = b + sum_t sum_l v[t,l] * I(x in R[t,l])
```

Where:

- `t` is a tree index.
- `l` is a leaf index inside tree `t`.
- `v[t,l]` is the leaf value.
- `R[t,l]` is the axis-aligned region defined by the split path to that leaf.
- `I(condition)` is an indicator function: `1` when the condition is true, otherwise `0`.

For a path with repeated splits on the same feature, the framework canonicalizes the path into interval constraints. For example:

```text
x <= 10, x > 2, x <= 8
```

becomes:

```text
I(2 < x <= 8)
```

This exact equation must reproduce `booster.predict(X)` within numerical tolerance. That is the fidelity contract.

The symbolic layer then searches for a simpler function:

```text
g(x) = beta_0 + beta_1*phi_1(x) + ... + beta_k*phi_k(x)
```

Where each `phi_i` is a candidate basis term such as:

```text
x
x**2
sqrt(x)
log(x)
exp(x)
sin(x), cos(x), tan(x)
1/x
1/x**2
x*y
x/y
x/y**2
x*y/z
x*y/z**2
```

The symbolic candidate is fitted to the tree teacher predictions, not directly to the original benchmark labels:

```text
y_teacher = f_tree(X)
g = sparse_fit(Phi(X), y_teacher)
```

The original dataset labels are kept only for evaluation metrics such as `RMSE vs data labels` and `R2 vs data labels`.

## 🔄 Pipeline

```text
Synthetic benchmark data
-> LightGBM training
-> exact tree IR extraction
-> exact prediction validation vs LightGBM
-> exact duplicate-region simplification
-> tree-guided symbolic basis ranking
-> sparse symbolic candidate fitting
-> summary, detailed, or JSON reporting
```

The default pipeline tries a small teacher portfolio and selects the best report using only tree-facing symbolic quality and complexity:

```text
report_score = RMSE(candidate, tree) / std(tree_predictions)
             + 0.005 * candidate_complexity
             + 0.00001 * exact_tree_term_count
```

This keeps model selection aligned with the extraction problem: explain the tree first, then measure how well the result also matches the data labels.

## 🧩 Implementation Structure

The public API keeps the simple function entry points used by the CLI and tests, while the main workflows are organized as small service classes:

- `DatasetRegistry` loads benchmark generators and evaluates source formulas.
- `PipelineRunner` orchestrates training, extraction, validation, simplification, symbolic discovery, and report selection.
- `LightGBMTreeExtractor` walks LightGBM tree dumps and creates the exact `EnsembleExpression`.
- `FidelityValidator` compares extracted expressions against model or booster predictions.
- `RegionSimplifier` performs conservative duplicate-region merging.
- `SymbolicDiscoveryEngine` coordinates basis generation, tree-guided ranking, sparse fitting, and candidate deduplication.

Compatibility wrappers such as `run_pipeline()`, `extract_ensemble()`, `validate_against_model()`, `merge_identical_regions()`, and `discover_symbolic_candidates()` remain available for direct use.

## 🔎 Symbolic Discovery In Detail

### 🧱 1. Build A Generic Basis Library

For every feature, Tree2Equation constructs generic terms from the feature values. For variables `x`, `y`, and `z`, the current library includes:

```text
x, y, z
x**2, y**2, z**2
1/x, 1/y, 1/z
1/x**2, 1/y**2, 1/z**2
sqrt(x), sqrt(y), sqrt(z)
log(x), log(y), log(z)
exp(x), exp(y), exp(z)
sin(x), cos(x), tan(x), ...
x*y, x*z, y*z
x/y, x/z, y/x, y/z, z/x, z/y
x/y**2, x/z**2, ...
x*y/z, x*z/y, y*z/x
x*y/z**2, x*z/y**2, y*z/x**2
```

This is deliberately generic. The gravity benchmark does not receive a special `m1*m2/r**2` hint. That shape is possible because the grammar contains generic products and inverse-square denominators for any compatible feature triple.

Unary functions are domain guarded before fitting: `sqrt` is generated only for non-negative sampled values, `log` only for positive values, and `exp` and `tan` are filtered to avoid non-finite or numerically explosive columns.

### 🧭 2. Rank Terms With Tree Guidance

Each basis term is ranked before sparse fitting. The rank combines three signals:

```text
rank(phi) = abs(corr(phi(X), y_teacher))
          + 0.05 * log1p(tree_guidance(phi))
          + 0.01 * log1p(std(phi(X)) / std(y_teacher))
          - 0.002 * complexity(phi)
```

The tree guidance is extracted from the LightGBM split paths:

- Features that appear often in leaf paths receive more support.
- Feature pairs that co-occur along paths receive pair support.
- More complex terms receive a small penalty.

This makes the search tree-aware without injecting benchmark-specific formulas.

### 📐 3. Fit Sparse Candidates

Tree2Equation fits two kinds of candidates:

- Single-term linear regressions for each ranked basis term.
- Multi-term sparse regressions using Orthogonal Matching Pursuit.

For a selected basis matrix `Phi`, the fitted expression is:

```text
g(X) = beta_0 + Phi(X) * beta
```

Coefficients are estimated against `y_teacher`, the LightGBM predictions on the sampled domain.

### 📊 4. Score Candidates

Candidate quality is scored against the tree teacher:

```text
RMSE_tree = sqrt(mean((g(X) - y_teacher)**2))

R2_tree = 1 - sum((g(X) - y_teacher)**2)
            / sum((y_teacher - mean(y_teacher))**2)

score = RMSE_tree / std(y_teacher) + 0.01 * complexity
```

The data-label metrics are reported separately:

```text
RMSE_data = sqrt(mean((g(X) - y_data)**2))

R2_data = 1 - sum((g(X) - y_data)**2)
           / sum((y_data - mean(y_data))**2)
```

This distinction matters. If `R2_tree` is strong but `R2_data` is weak, the symbolic formula is explaining the trained tree but the tree itself may not have learned the underlying law well enough.

## 🌲 Exact Tree Extraction

The exact extractor reads `booster.dump_model()` and walks every tree recursively.

For every internal LightGBM split:

```text
x_j <= theta
```

The extractor creates two predicates:

```text
left:  x_j <= theta
right: x_j > theta
```

For every leaf, it stores:

```text
LeafTerm(
    tree_index=t,
    leaf_index=l,
    value=v[t,l],
    region=canonical_region_from_path
)
```

The full ensemble is then evaluated as a sum over all active leaf regions. This representation is lossless for the supported LightGBM split type: numeric `<=` splits.

## ✂️ Simplification

The simplifier is intentionally conservative. It groups leaf terms by canonical region key and sums their values:

```text
v_simplified(R) = sum(v_i for all leaf terms with region R)
```

When `zero_tolerance = 0.0`, this simplification is exact. It merges duplicate regions but does not yet perform approximate interval union, adjacent-region merging, or symbolic algebra over neighboring boxes.

## ⚖️ Benchmark Fairness

The benchmark code contains formulas because it must generate synthetic datasets. Those formulas are not passed to symbolic discovery as privileged hints.

The current fairness policy is:

- No `symbolic_hints` field in runtime datasets.
- No `known_constants` field in runtime datasets.
- No `reference_formula` field in runtime datasets.
- Symbolic fitting uses only LightGBM teacher predictions.
- Symbolic ranking uses only teacher predictions, generic basis statistics, and tree split guidance.
- Dataset labels are used for LightGBM training and final evaluation metrics, not for symbolic candidate fitting or ranking.

This means the framework can honestly fail. For example, if the LightGBM teacher approximates a gravity benchmark mostly as a function of `r`, the best symbolic candidate may be an `r`-only expression rather than the physical law. That is a useful diagnostic, not a failure of reporting.

## 🧪 Supported Benchmarks

Run any benchmark with `--mode <name>`, or run all benchmarks with `--mode all`.

| Mode | Law | Variables | Target |
| --- | --- | --- | --- |
| `hooke` | `F = -k*x` | `k`, `x` | `F` |
| `gravity` | `F = G*m1*m2/r**2` | `m1`, `m2`, `r` | `F` |
| `newton` | `F = m*a` | `m`, `a` | `F` |
| `ohm` | `V = I*R` | `I`, `R` | `V` |
| `kinetic_energy` | `E = 0.5*m*v**2` | `m`, `v` | `E` |
| `einstein_energy` | `E = m*c**2` | `m` | `E` |
| `ideal_gas` | `P = n*R*T/V` | `n`, `T`, `V` | `P` |
| `coulomb` | `F = ke*q1*q2/r**2` | `q1`, `q2`, `r` | `F` |
| `pendulum` | `T = 2*pi*sqrt(L/g)` | `L` | `T` |
| `wave_speed` | `v = f*wavelength` | `f`, `wavelength` | `v` |
| `hydrostatic_pressure` | `P = rho*g*h` | `rho`, `h` | `P` |

Constants such as `G`, `ke`, `R`, `g`, and `c` are used only by the data generator to create numeric labels.

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

The project currently depends on:

- `numpy` for dataset generation and vectorized evaluation.
- `lightgbm` for the teacher model.
- `scikit-learn` for train/test splits, metrics, linear regression, and sparse regression.
- `sympy` for symbolic expression rendering.
- `pytest` for tests.

## 🚀 Usage

Run the default Hooke benchmark:

```bash
python main.py
```

Run a specific benchmark:

```bash
python main.py --mode gravity
python main.py --mode kinetic_energy
python main.py --mode ideal_gas
```

Run every benchmark in one command:

```bash
python main.py --mode all --fast
```

Print detailed diagnostics, including exact tree terms and candidate rankings:

```bash
python main.py --mode hooke --output detailed --show-terms 20
```

Print machine-readable JSON:

```bash
python main.py --mode all --fast --output json
```

Use the faster profile for exploratory runs:

```bash
python main.py --mode all --fast
```

Advanced options are accepted but hidden from normal help output:

```bash
python main.py --mode gravity --samples 12000 --seed 7
python main.py --mode hooke --profile high_fidelity
python main.py --mode all --fast --estimators 60 --max-depth 3
python main.py --mode ohm --skip-symbolic --output detailed
```

Available training profiles:

| Profile | Purpose |
| --- | --- |
| `extractable` | Shallow model designed to improve symbolic recoverability. |
| `standard` | Balanced baseline for predictive accuracy and manageable trees. |
| `high_fidelity` | Higher-capacity teacher for noiseless formula data. |

## 📖 Reading The Output

The summary report starts with the best symbolic approximation:

```text
Best symbolic approximation:
  -0.91806689*k*x - 0.27912674
  confidence: medium
  RMSE vs tree: 5.66712
  R2 vs tree: 0.992213
  RMSE vs data labels: 5.71055
  R2 vs data labels: 0.993284
```

Interpretation:

- `RMSE vs tree` measures how well the symbolic formula approximates the LightGBM teacher.
- `R2 vs tree` is the main discovery-quality signal.
- `RMSE vs data labels` measures how well the symbolic formula matches the original generated labels.
- `R2 vs data labels` helps diagnose whether the teacher learned the underlying benchmark law.
- `confidence` is a reporting label based on the final candidate quality and complexity.

The exact extraction section reports whether the tree IR is faithful:

```text
Exact tree extraction:
  fidelity: PASS
  trees: 60
  exact leaf terms: 472
  simplified terms: 385
```

`fidelity: PASS` means the extracted `EnsembleExpression` reproduces LightGBM predictions on the validation sample within tolerance.

## 🧾 JSON Output

For one benchmark, JSON output is a single object. For `--mode all`, JSON output is a list of objects.

Each object contains:

- `benchmark`: dataset mode.
- `features`: feature names used by the dataset.
- `training_profile`: resolved LightGBM profile and parameters.
- `model_metrics`: teacher RMSE against data labels on the test split.
- `exact_tree`: exact extraction fidelity and tree term counts.
- `simplified_tree`: simplification statistics.
- `symbolic_candidates`: ranked symbolic formulas and metrics.

## 🗂️ Project Structure

```text
trees2equation/
  main.py
  requirements.txt
  README.md
  tree2equation/
    datasets.py
    extractor.py
    ir.py
    modeling.py
    pipeline.py
    reporting.py
    simplifier.py
    symbolic_discovery.py
    validation.py
  tests/
    test_tree2equation.py
```

Module responsibilities:

- `tree2equation/datasets.py`: physics benchmark generation and dataset registry.
- `tree2equation/modeling.py`: LightGBM training profiles and warning-safe prediction.
- `tree2equation/pipeline.py`: end-to-end orchestration and teacher report selection.
- `tree2equation/extractor.py`: conversion from `booster.dump_model()` to exact tree IR.
- `tree2equation/ir.py`: predicates, intervals, regions, leaf terms, and ensemble expressions.
- `tree2equation/validation.py`: fidelity checks against LightGBM predictions.
- `tree2equation/simplifier.py`: exact duplicate-region merging.
- `tree2equation/symbolic_discovery.py`: generic basis generation, tree guidance, sparse fitting, and candidate scoring.
- `tree2equation/reporting.py`: summary, detailed, and JSON output.

## ➕ Adding A New Benchmark

To add a new physical law:

1. Add a generator function in `tree2equation/datasets.py` that returns a `Dataset`.
2. Add a source-formula evaluator in `FORMULA_EVALUATORS`.
3. Register the generator in `DATASET_GENERATORS`.
4. Add the mode to the README benchmark table.
5. Run `pytest`.

Example shape:

```python
def generate_example_data(n_samples: int = 5000, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, 10.0, n_samples)
    y = rng.uniform(1.0, 10.0, n_samples)
    X = np.column_stack([x, y])
    target = x * y

    return Dataset(
        mode="example",
        X=X,
        y=target,
        feature_names=("x", "y"),
        feature_ranges=((1.0, 10.0), (1.0, 10.0)),
        target_name="z",
    )
```

## ✅ Testing

Run the full test suite:

```bash
pytest
```

The tests cover:

- Region canonicalization.
- Exact extraction fidelity against LightGBM.
- Exact simplification preservation.
- Dataset registry consistency.
- CLI `all` mode expansion.
- Symbolic discovery behavior.
- Rich basis generation with guarded unary functions.
- Regression protection against label-driven symbolic ranking.
- Summary and JSON rendering.

## 🚧 Current Limitations

- Only numeric LightGBM `<=` splits are supported by the exact extractor.
- The exact simplifier currently merges duplicate canonical regions only.
- The symbolic basis is generic and domain guarded; it does not use benchmark-specific formulas or dimensional-analysis hints.
- Some benchmarks may therefore be evaluated honestly without recovering the textbook form.
- High-capacity teachers can improve predictive fidelity but produce larger exact tree equations.
- A symbolic candidate can only be as good as the teacher behavior it is asked to distill.

## 🧭 Research Roadmap

- Make basis libraries configurable and add domain-specific function groups.
- Add dimensional-analysis-inspired feature generation.
- Add boundary-aware sampling from LightGBM split thresholds.
- Add interval union and adjacent-region merging for more aggressive exact simplification.
- Add bootstrap stability scoring for symbolic candidates.
- Add teacher comparison diagnostics across profiles.
- Add Markdown and notebook report exporters.
