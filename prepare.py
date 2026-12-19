"""Optional rebuild of the two-column snapshot from the original Kaggle file."""
import hashlib
import sys
from pathlib import Path
import pandas as pd

source = Path(sys.argv[1])
sha = "0882bdab61b86a55a326dfd67cdb678458260eca2c86bca5b41ec33374aff25a"
assert hashlib.sha256(source.read_bytes()).hexdigest() == sha, "Expected December 3 snapshot"
df = pd.read_csv(source, usecols=["job_id", "job_category", "all_skills"])
assert df.job_id.is_unique and len(df) == 36250
df[["job_category", "all_skills"]].to_csv(Path(__file__).parent / "data/jobs.csv.gz", index=False)
