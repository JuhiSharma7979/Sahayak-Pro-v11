# Sahayak-Pro v11

**A Government Scheme Assistance System**

Sahayak-Pro v11 is a Python-based prototype designed to assist users with government scheme information, eligibility verification, safety checks, and claim verification.

## Features
- Input validation and safety guards
- BM25-based information retrieval
- Rule-based eligibility verification
- Neuro-symbolic claim verification
- Benchmark evaluation

## Project Structure
- `config.py` – Configuration
- `guards.py` – Input and safety validation
- `retrieval.py` – Information retrieval
- `neuro_symbolic.py` – Eligibility and claim verification
- `pipeline.py` – Main processing pipeline
- `benchmark_eval.py` – Benchmark evaluation

## Requirements
- Python 3.12 or later
- No external dependencies for the current implementation

## Run Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Sahayak-Pro-v11
```

Run the benchmark:

```bash
python benchmark_eval.py
```

## Benchmark Results

The included benchmark reports:
- Input guard accuracy: 100%
- Safety emergency accuracy: 100%
- Retrieval and eligibility accuracy: 100%
- NLI claim faithfulness: 100%

These figures represent the included test cases and should not be interpreted as independently validated real-world accuracy.

## License
To be specified.
