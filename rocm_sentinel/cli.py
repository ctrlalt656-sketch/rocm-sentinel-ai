import argparse
import sys
import json
from .engine import SentinelInferenceEngine
from .config import get_hardware_config

def main():
    parser = argparse.ArgumentParser(
        description="ROCm-Sentinel AI: High-Performance Cyber Threat Detection"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Hardware status
    subparsers.add_parser("hardware", help="Show hardware and AMD ROCm accelerator status")

    # Scan payload
    scan_parser = subparsers.add_parser("scan", help="Scan a test payload string")
    scan_parser.add_argument("--payload", type=str, required=True, help="Input payload to scan")

    # Server
    server_parser = subparsers.add_parser("serve", help="Run FastAPI API server")
    server_parser.add_argument("--host", type=str, default="0.0.0.0")
    server_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "hardware":
        config = get_hardware_config()
        print(json.dumps(config.__dict__, indent=2))
    elif args.command == "scan":
        engine = SentinelInferenceEngine()
        result = engine.inspect_payload(args.payload)
        print(json.dumps(result, indent=2))
    elif args.command == "serve":
        import uvicorn
        uvicorn.run("rocm_sentinel.api:app", host=args.host, port=args.port, reload=False)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
