"""Launch the local portfolio demo using the bundled synthetic fixture."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('service', choices=['backend', 'dashboard'])
    args = parser.parse_args()
    env = os.environ.copy()
    if args.service == 'backend':
        env.setdefault('SKYGUARD_MODEL_PATH', str(ROOT / 'demo_fixture' / 'skyguard_model.pkl'))
        env.setdefault('SKYGUARD_DEMO_CSV', str(ROOT / 'demo_fixture' / 'kolkata_aws_injected.csv'))
        env.setdefault('SKYGUARD_DB_PATH', str(ROOT / 'data' / 'demo.db'))
        command = [sys.executable, '-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', '8000', '--workers', '1']
    else:
        env.setdefault('SKYGUARD_API_URL', 'http://127.0.0.1:8000')
        command = [sys.executable, '-m', 'streamlit', 'run', 'dashboard/app.py', '--server.address', '127.0.0.1', '--server.port', '8501']
    try:
        return subprocess.call(command, cwd=ROOT, env=env)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
