# EC2 Standalone Kotak Neo L8 Data Collector

Completely independent folder — **zero imports** from the main repository.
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
nano .env          # fill NEO_CONSUMER_KEY, NEO_MOBILE_NUMBER, NEO_UCC, NEO_MPIN
chmod +x start_daily.sh stop_daily.sh
```

## 2. Daily Start & Stop

- **Start:** `./start_daily.sh` (runs `--auth-only` in the foreground: if `./data/kotak_session.json` is still valid today it starts silently with **no TOTP prompt**; if expired, it asks once for your 6-digit TOTP, saves `./data/kotak_session.json`, then launches the collector in the background with `--no-prompt`)
- **Stop:** `./stop_daily.sh` (sends `SIGTERM`, flushes buffer, compacts `ticks.parquet`)
- **Logs:** `logs/YYYY-MM-DD.log`
- **Data:** `data/kotak_ticks/date=YYYY-MM-DD/ticks.parquet`
- **Session cache:** `data/kotak_session.json` (self-contained inside `ec2_collector/`; note that **Kotak Neo JWTs expire daily**, so this avoids re-entering TOTP on same-day restarts, not across all 60 days)

### Optional Cron (IST timezone — fully unattended with `NEO_TOTP_SECRET`)
Lock down credentials first:
```bash
chmod 600 .env
```
Then add via `crontab -e`:
```cron
CRON_TZ=Asia/Kolkata
# Start daily at 09:10 IST Mon-Fri (auto-generates TOTP when NEO_TOTP_SECRET is set)
10 9 * * 1-5 /home/ubuntu/ec2_collector/start_daily.sh
# Stop cleanly at 15:45 IST Mon-Fri (auto-stop also built into collect.py)
45 15 * * 1-5 /home/ubuntu/ec2_collector/stop_daily.sh
```

## 3. Transfer Back After 60 Days

From your Windows machine:
```powershell
scp -r ubuntu@<EC2_IP>:~/ec2_collector/data/kotak_ticks/* C:\quat_data\bronze\kotak_ticks\
```

> **Note:** `collect.py` is strictly **read-only** — it never imports or calls any order placement, modify, or cancel API.
