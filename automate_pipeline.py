#!/usr/bin/env python3
"""
Master Automation Script for YOLOv8x Project
Orchestrates all steps from backup to final report generation
"""
import os
import sys
import subprocess
import argparse
from pathlib import Path
from datetime import datetime

def run_step(step_num, script_name, description):
    """Run a single automation step"""
    print(f"\n{'='*70}")
    print(f"Step {step_num}: {description}")
    print(f"{'='*70}")
    script_path = Path("scripts") / script_name
    if not script_path.exists():
        print(f"⚠️  Script not found: {script_path}")
        return False
    try:
        result = subprocess.run([sys.executable, str(script_path)], check=True)
        print(f"✓ Step {step_num} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Step {step_num} failed with error: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Full YOLOv8x Project Automation")
    parser.add_argument('--full', action='store_true', help='Run all steps')
    parser.add_argument('--steps', type=str, help='Run specific steps (e.g., "1,2,3" or "1-5")')
    parser.add_argument('--skip-training', action='store_true', help='Skip training steps (9,10)')
    args = parser.parse_args()
    
    steps = [
        (1, "01_backup_project.py", "Backup Project"),
        (2, "02_scan_and_clean.py", "Scan & Clean"),
        (3, "03_prepare_dataset.py", "Prepare Dataset"),
        (4, "04_validate_dataset.py", "Validate Dataset"),
        (5, "05_unify_configs.py", "Unify Configs"),
        (6, "06_clean_data.py", "Clean Data"),
        (7, "07_setup_training.py", "Setup Training"),
        (8, "08_tune_hyperparameters.py", "Tune Hyperparameters"),
        (9, "09_train_baseline.py", "Train Baseline"),
        (10, "10_train_full.py", "Train Full Model"),
        (11, "11_evaluate_model.py", "Evaluate Model"),
        (12, "12_train_classifier.py", "Train Classifier"),
        (13, "13_generate_reports.py", "Generate Reports"),
    ]
    
    if args.skip_training:
        steps = [s for s in steps if s[0] not in [9, 10]]
    
    print("YOLOv8x Project Full Automation")
    print(f"Started: {datetime.now()}")
    for step_num, script, desc in steps:
        if not run_step(step_num, script, desc):
            print(f"\n⚠️  Automation stopped at step {step_num}")
            sys.exit(1)
    print(f"\n✓ All steps completed! Finished: {datetime.now()}")

if __name__ == "__main__":
    main()
