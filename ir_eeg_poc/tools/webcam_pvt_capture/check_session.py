"""Decode saved video and audit frame/event logs, without scoring any model."""
import argparse
import json
from pathlib import Path
from capture_core import audit_session, write_json

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('session', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit_session(args.session)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
