# EC2 Standalone Kotak Neo L8 Data Collector (v2)

Completely independent folder — **zero imports** from the main repository. Strictly **read-only** (no order placement, modification, or cancellation code).

Instance: **`t3.micro` (1 GB RAM) in `ap-south-1` (Mumbai)** running Ubuntu 24.04 (auto-start before `09:10 IST`, auto-stop at `>= 16:20 IST` Mon–Fri via EventBridge Scheduler).

## 1. Setup on EC2

From WSL bash (or `rsync` excluding `.env`, `.venv`, `data/`, `logs/`, `__pycache__/`):

```bash
scp -r ml/collector ubuntu@<EC2_IP>:~/ec2_collector
ssh ubuntu@<EC2_IP>
cd ~/ec2_collector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
nano .env          # fill NEO_* credentials + optional QUAT_S3_BUCKET / AWS_REGION
chmod 600 .env
chmod +x start_daily.sh stop_daily.sh upload_to_s3.sh install_cron.sh
```

## 2. Automated Daily Schedule (Mon–Fri IST)

Run once on EC2:

```bash
bash ~/ec2_collector/install_cron.sh
```

This installs (idempotently, in `CRON_TZ=Asia/Kolkata`):
- **`09:10 IST` Mon–Fri:** `start_daily.sh` — auto-generates TOTP from `NEO_TOTP_SECRET`, skips weekends & holidays in `market_hours.yaml`, backfills 1-min candles separately if started late, streams L8 `5×5` depth + Black-76 IV/Greeks.
- **`15:47 IST` Mon–Fri:** `stop_daily.sh` — safety backstop; `collect.py` also self-stops, compacts `ticks_v2.parquet`, logs gaps to `gaps.jsonl`, and writes `quality_report.json` (market-hours clipped `09:15–15:45 IST`).
- **`16:05 IST` Mon–Fri:** `upload_to_s3.sh --prune-verified` — uploads `{ticks_v2.parquet, gaps.jsonl, quality_report.json}` to private S3 (`QUAT_S3_BUCKET`, using EC2 IAM role with no static AWS keys). Safe no-op if `QUAT_S3_BUCKET` is unset.

### S3 Upload & Pruning Safety
- Scans **all** `date=*` folders so missed days retry automatically on the next run.
- Skips today's folder while `collect.py` is running, or any folder missing `quality_report.json`.
- Verifies remote S3 `ContentLength` matches the local byte size **exactly** before removing local `ticks_v2.parquet` and `parts/`.
- Keeps lightweight `gaps.jsonl` and `quality_report.json` (~2 KB/day) on EC2.
- Logs to `logs/s3_upload.log`.
- If using AWS EventBridge Scheduler to auto-stop EC2, schedule stop for **`16:20 IST` Mon–Fri** or later so the `16:05` upload always finishes first.

## 3. Outputs (Under `~/ec2_collector/data/`)

- **Live v2 ticks:** `data/kotak_ticks/schema=v2/date=YYYY-MM-DD/ticks_v2.parquet`
- **Gap log:** `data/kotak_ticks/schema=v2/date=YYYY-MM-DD/gaps.jsonl`
- **Daily quality report:** `data/kotak_ticks/schema=v2/date=YYYY-MM-DD/quality_report.json`
- **Separate 1-min candle backfill:** `data/kotak_candles_backfill/date=YYYY-MM-DD/candles_1min.parquet` (`microstructure_usable=False`, ~64 KB/day)
- **Daily scrip master:** `data/kotak_scrip_master/date=YYYY-MM-DD/nifty_nse_fo.parquet` (~48 KB/day)
- **Logs:** `logs/YYYY-MM-DD.log` and `logs/s3_upload.log`

## 4. Sync Back to Local PC (From S3)

No need to care about rotating EC2 public IPs:

```powershell
# PowerShell
.venv\Scripts\python.exe scripts\sync_from_s3.py --bucket option-storage-bucket --run-backfill --run-dataset
```

```bash
# WSL bash
./.venv/Scripts/python.exe scripts/sync_from_s3.py --bucket option-storage-bucket --run-backfill --run-dataset
```

Use `--dry-run` to preview. Downloads atomically to `C:\quat_data\bronze\kotak_ticks\schema=v2\`, skips matching sizes, and prints QA progress toward **125 usable days**.

## 5. Legacy 35-Col Black-76 Recompute & Tests

```bash
# Offline legacy recompute (read-only on source)
python3 recompute_iv_black76.py --input /path/to/old/ticks.parquet

# Run unit tests locally from repo root
.venv\Scripts\python.exe -m pytest ml/collector/tests/test_collector.py -q
```
