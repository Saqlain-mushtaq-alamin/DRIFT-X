import shutil
from pathlib import Path

dest = Path("results/v4/INVALID_phase5_duplication")
dest.mkdir(parents=True, exist_ok=True)
parts_dest = dest / "parts"
parts_dest.mkdir(parents=True, exist_ok=True)

v4_dir = Path("results/v4")

# Move budget files
for pattern in ["budget_sea_*", "budget_agrawal_*", "budget_hyperplane_*", "budget_rbf_*", "PHASE_5*"]:
    for f in v4_dir.glob(pattern):
        if f.is_file():
            shutil.move(str(f), str(dest / f.name))
            print(f"Moved {f.name} -> {dest}")

# Move standard generator parts
parts_dir = v4_dir / "parts"
if parts_dir.exists():
    for prefix in ["sea_", "agrawal_", "hyperplane_", "rbf_"]:
        for f in parts_dir.glob(f"{prefix}*"):
            if f.is_file():
                shutil.move(str(f), str(parts_dest / f.name))
                print(f"Moved parts/{f.name} -> {parts_dest}")

print("Quarantine complete.")

