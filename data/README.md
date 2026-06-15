# Data Layout

Raw datasets are not stored in Git. Download them from the official project pages listed in `DATA_CARD.md`, then place them under:

```text
data/raw/DRIVE/
data/raw/CHASE_DB1/
```

Prepare unified processed data with:

```bash
python scripts/prepare_drive.py --raw_dir data/raw/DRIVE --out_dir data/processed/DRIVE
python scripts/prepare_chase.py --raw_dir data/raw/CHASE_DB1 --out_dir data/processed/CHASE_DB1
```

The processed folders contain PNG images, binary masks, FOV masks, split files, and `dataset_summary.csv`. Do not use synthetic quick-test data for report results.

