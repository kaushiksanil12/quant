# EC2 Standalone Kotak Neo L8 Data Collector (v2)

Completely independent folder — **zero imports** from the main repository. Strictly **read-only** (no order placement/modify/cancel code).

Recommended instance: **`t4g.small` or `t3.small` in `ap-south-1` (Mumbai)** running Ubuntu 24.04.

## 1. Setup on EC2

```bash
scp -r ec2_collector ubuntu@<EC2_IP>:~/ec2_collector
ssh ubuntu@<EC2_IP>
cd ~/ec2_collector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
nano .env          # fill NEO_CONSUMER_KEY, NEO_MOBILE_NUMBER, NEO_UCC, NEO_MPIN, NEO_TOTP_SECRET
chmod 600 .env
chmod +x start_daily.sh stop_daily.sh install_cron.sh
```

## 2. Enable Fully Automatic Daily Start & Stop (Mon–Fri IST)

Run once on EC2:
```bash
bash ~/ec2_collector/install_cron.sh
```
This installs (idempotently, in `CRON_TZ=Asia/Kolkata`):
- **`09:10 IST` Mon–Fri:** `start_daily.sh` (auto-generates TOTP from `NEO_TOTP_SECRET`, skips weekends & holidays listed in `market_hours.yaml`, backfills 1-min candles separately if started after `09:15 IST`, streams L8 `5×5` depth + Black-76 IV/Greeks).
- **`15:47 IST` Mon–Fri:** `stop_daily.sh` (safety backstop; `collect.py` also self-stops at `15:47 IST`, flushes/compacts `ticks_v2.parquet`, logs gaps to `gaps.jsonl`, and writes `quality_report.json`).

## 3. Outputs (Self-Contained Under `ec2_collector/data/`)

- **Live v2 ticks:** `data/kotak_ticks/schema=v2/date=YYYY-MM-DD/ticks_v2.parquet`
- **Gap log:** `data/kotak_ticks/schema=v2/date=YYYY-MM-DD/gaps.jsonl`
- **Daily quality report:** `data/kotak_ticks/schema=v2/date=YYYY-MM-DD/quality_report.json`
- **Separate 1-min candle backfill:** `data/kotak_candles_backfill/date=YYYY-MM-DD/candles_1min.parquet` (`microstructure_usable=False`)
- **Daily scrip master:** `data/kotak_scrip_master/date=YYYY-MM-DD/nifty_nse_fo.parquet`
- **Logs:** `logs/YYYY-MM-DD.log`

## 4. Legacy 35-Col Black-76 Recompute (Read-Only on Source)

```bash
python3 recompute_iv_black76.py --input /path/to/old/ticks.parquet
```
Writes sibling `ticks_recomputed_b76.parquet` without touching the original.

## 5. Transfer Back After 60 Days

From your Windows machine:
```powershell
scp -r ubuntu@<EC2_IP>:~/ec2_collector/data/kotak_ticks/schema=v2/* C:\quat_data\bronze\kotak_ticks\schema=v2\
```
