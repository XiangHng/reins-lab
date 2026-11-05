# Validation results

Local validation of the publication snapshot, 4 November 2026.

| Check | Result |
|---|---|
| Python tests | 83 passed: treaty arithmetic, statistical identities, calibration, source validation, conditional severity, temporal split and paired simulation checks |
| Real-data build | 2,167 observed claims; 1,504 training / 663 holdout; 200 successful year-block fits; 18 model/coverage combinations |
| Historical payment verification | All 66 year/coverage pairs checked with independent arithmetic |
| Real evidence | Source/output SHA-256, CSV/JSON/JavaScript parity, cash identities and homepage links checked |
| Synthetic evidence | Retained numerical exports verified, including 10 representative full-size reruns; the memo was regenerated after editorial changes |
| JavaScript checks | Both dashboards: selection, reset, historical replay, export parity, invalid decisions and missing-data fallback |
| Browser | Offline loading, model and cover changes, reset, both dashboards, mobile dimensions, runtime exceptions and PDF export; execution details in data/browser-validation-v3.json |
| Publication package | Checked for user-home paths, selected credential patterns, private working documents and broken Markdown links |

Environment: Python 3.14.7; NumPy 2.5.3; SciPy 1.18.1; pytest 9.1.1; Node.js 24.21.0. Exact direct Python versions are recorded in requirements-tested.txt.

The full real-data study was rebuilt. The full synthetic parameter/design-screen build was not rerun for this packaging revision; its retained outputs and representative reruns were checked. No hosted GitHub Actions result is asserted here.

The source snapshot and observed-data transformations are documented in DATA_SOURCES.md. A passing implementation check does not resolve missing exposure, quote or event information; those modeling limits are documented in REAL_MODEL_CARD.md.
