# auto_retrain_scheduler.py - AUTOMATED RETRAINING SCHEDULER
# Automatically retrains models on schedule
# Critical for maintaining edge in crypto markets

import os
import sys
import time
import schedule
import subprocess
from datetime import datetime, timedelta
import json
import pandas as pd
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))


class AutoRetrainScheduler:
    """
    Automated Retraining Scheduler

    Features:
    - Retrains models every N days (default: 5)
    - Uses rolling window (default: 20 days)
    - Adaptive volatility detection
    - Performance tracking
    - Automatic model replacement if better
    - Email/log notifications
    """

    def __init__(self, retrain_interval_days: int = 5,
                 lookback_days: int = 20,
                 use_adaptive: bool = True):
        """
        Initialize auto-retrain scheduler

        Args:
            retrain_interval_days: Days between retraining (default: 5)
            lookback_days: Training window (default: 20)
            use_adaptive: Use adaptive volatility window (default: True)
        """
        self.retrain_interval_days = retrain_interval_days
        self.lookback_days = lookback_days
        self.use_adaptive = use_adaptive

        self.model_dir = 'models/BTC-USD'
        self.backup_dir = 'models/BTC-USD/backups'
        self.log_file = f'logs/autotrain_{datetime.now().strftime("%Y%m%d")}.log'

        os.makedirs(self.backup_dir, exist_ok=True)
        os.makedirs('logs', exist_ok=True)

    def log(self, message: str):
        """Log message to file and console"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] {message}"
        print(log_msg)

        with open(self.log_file, 'a') as f:
            f.write(log_msg + '\n')

    def backup_current_models(self):
        """Backup current models before retraining"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = os.path.join(self.backup_dir, timestamp)
        os.makedirs(backup_path, exist_ok=True)

        # Copy all model files
        import shutil
        for file in Path(self.model_dir).glob('*.joblib'):
            shutil.copy2(file, backup_path)
        for file in Path(self.model_dir).glob('*.pth'):
            shutil.copy2(file, backup_path)

        self.log(f"[BACKUP] Models backed up to {backup_path}")
        return backup_path

    def get_model_performance(self) -> dict:
        """Get performance of current models"""
        metadata_file = os.path.join(self.model_dir, 'training_metadata.json')

        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            return metadata.get('accuracies', {})
        else:
            return {}

    def should_retrain(self) -> bool:
        """Check if retraining is needed"""
        metadata_file = os.path.join(self.model_dir, 'training_metadata.json')

        if not os.path.exists(metadata_file):
            self.log("[CHECK] No metadata found - retraining needed")
            return True

        with open(metadata_file, 'r') as f:
            metadata = json.load(f)

        # Check last training date
        last_trained = datetime.fromisoformat(metadata.get('trained_date', '2000-01-01'))
        days_since_training = (datetime.now() - last_trained).days

        self.log(f"[CHECK] Last trained: {last_trained.strftime('%Y-%m-%d')} ({days_since_training} days ago)")

        if days_since_training >= self.retrain_interval_days:
            self.log(f"[CHECK] Retraining needed (>= {self.retrain_interval_days} days)")
            return True
        else:
            self.log(f"[CHECK] No retraining needed yet")
            return False

    def download_latest_data(self):
        """Download latest market data"""
        self.log("[DATA] Downloading latest BTC data...")

        try:
            # Run data downloader (downloads last 30 days to update)
            result = subprocess.run(
                ['python', 'scripts/download_data.py', '--symbol', 'BTC/USD', '--days', '30'],
                capture_output=True,
                text=True,
                timeout=600
            )

            if result.returncode == 0:
                self.log("[DATA] Download successful")
                return True
            else:
                self.log(f"[DATA ERROR] {result.stderr}")
                return False

        except Exception as e:
            self.log(f"[DATA ERROR] {e}")
            return False

    def retrain_models(self):
        """Retrain all models using rolling window"""
        self.log("="*80)
        self.log("STARTING AUTOMATED RETRAINING")
        self.log("="*80)

        # Backup current models
        backup_path = self.backup_current_models()

        # Get current performance
        old_performance = self.get_model_performance()
        self.log(f"[OLD MODELS] Performance: {old_performance}")

        # Download latest data
        if not self.download_latest_data():
            self.log("[ERROR] Failed to download data - aborting")
            return False

        # Run rolling window training
        self.log("[TRAIN] Starting rolling window training...")

        cmd = [
            'python', 'scripts/rolling_window_trainer.py',
            '--lookback', str(self.lookback_days),
            '--output', self.model_dir
        ]

        if self.use_adaptive:
            cmd.append('--adaptive')
            self.log("[TRAIN] Using adaptive volatility window")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )

            if result.returncode == 0:
                self.log("[TRAIN] Training successful")
                self.log(result.stdout)

                # Get new performance
                new_performance = self.get_model_performance()
                self.log(f"[NEW MODELS] Performance: {new_performance}")

                # Compare performance
                if self._is_better_performance(old_performance, new_performance):
                    self.log("[SUCCESS] New models are better - keeping them")
                    self._send_notification("Retraining successful - new models deployed")
                    return True
                else:
                    self.log("[WARNING] New models are worse - restoring backup")
                    self._restore_backup(backup_path)
                    self._send_notification("Retraining completed but old models kept (better performance)")
                    return False

            else:
                self.log(f"[TRAIN ERROR] {result.stderr}")
                self._restore_backup(backup_path)
                self._send_notification("Retraining failed - models restored from backup")
                return False

        except Exception as e:
            self.log(f"[TRAIN ERROR] {e}")
            self._restore_backup(backup_path)
            return False

    def _is_better_performance(self, old_perf: dict, new_perf: dict) -> bool:
        """Compare model performance"""
        if not old_perf:
            return True  # No old performance, accept new

        # Calculate average accuracy
        old_avg = sum(old_perf.values()) / len(old_perf) if old_perf else 0
        new_avg = sum(new_perf.values()) / len(new_perf) if new_perf else 0

        improvement = new_avg - old_avg

        self.log(f"[COMPARE] Old avg: {old_avg:.4f} | New avg: {new_avg:.4f} | Diff: {improvement:+.4f}")

        # Accept if improvement or within 1% (random variance)
        return improvement >= -0.01

    def _restore_backup(self, backup_path: str):
        """Restore models from backup"""
        import shutil

        self.log(f"[RESTORE] Restoring models from {backup_path}")

        for file in Path(backup_path).glob('*'):
            dest = os.path.join(self.model_dir, file.name)
            shutil.copy2(file, dest)

        self.log("[RESTORE] Models restored successfully")

    def _send_notification(self, message: str):
        """Send notification (email, Slack, etc.)"""
        # TODO: Implement email/Slack notifications
        self.log(f"[NOTIFICATION] {message}")

    def run_scheduled_retrain(self):
        """Run retraining if schedule says so"""
        self.log("\n" + "="*80)
        self.log("SCHEDULED RETRAINING CHECK")
        self.log("="*80)

        if self.should_retrain():
            self.retrain_models()
        else:
            self.log("[SKIP] No retraining needed at this time")

    def start_scheduler(self):
        """Start the automatic scheduler"""
        self.log("="*80)
        self.log("AUTO-RETRAIN SCHEDULER STARTED")
        self.log("="*80)
        self.log(f"Retrain interval: Every {self.retrain_interval_days} days")
        self.log(f"Lookback window: {self.lookback_days} days")
        self.log(f"Adaptive window: {self.use_adaptive}")
        self.log(f"Check schedule: Daily at 00:00 UTC")

        # Schedule daily check at midnight
        schedule.every().day.at("00:00").do(self.run_scheduled_retrain)

        # Also check immediately on startup
        self.log("\n[STARTUP] Running initial check...")
        self.run_scheduled_retrain()

        # Keep running
        self.log("\n[SCHEDULER] Now running. Press Ctrl+C to stop.\n")

        try:
            while True:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
        except KeyboardInterrupt:
            self.log("\n[SHUTDOWN] Scheduler stopped by user")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Automated retraining scheduler')
    parser.add_argument('--interval', type=int, default=5, help='Retrain interval in days (default: 5)')
    parser.add_argument('--lookback', type=int, default=20, help='Training lookback in days (default: 20)')
    parser.add_argument('--no-adaptive', action='store_true', help='Disable adaptive window')
    parser.add_argument('--once', action='store_true', help='Run once and exit (no scheduling)')

    args = parser.parse_args()

    scheduler = AutoRetrainScheduler(
        retrain_interval_days=args.interval,
        lookback_days=args.lookback,
        use_adaptive=not args.no_adaptive
    )

    if args.once:
        # Run once and exit
        scheduler.run_scheduled_retrain()
    else:
        # Start continuous scheduler
        scheduler.start_scheduler()


if __name__ == '__main__':
    main()
