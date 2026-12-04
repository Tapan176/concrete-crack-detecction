import argparse
import logging

import uvicorn

from . import config
from .api import create_app

LOCAL_HOSTS = ("127.0.0.1", "localhost")


def main() -> None:
    ap = argparse.ArgumentParser(prog="crackmon", description="Concrete beam crack monitor")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    local = args.host in LOCAL_HOSTS
    if not local and len(config.API_KEY) < 12:
        raise SystemExit("Listening on the network needs CRACKMON_API_KEY (12+ characters).")
    # the host check blocks DNS-rebinding pages from reaching a local server
    app = create_app(allowed_hosts=list(LOCAL_HOSTS) if local else None)
    print(f"Crack Monitor: http://{'localhost' if local else args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
