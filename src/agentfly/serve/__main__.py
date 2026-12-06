"""``python -m agentfly.serve --factory pkg.mod:function``: serve the :class:`EpisodeService` the factory makes."""

import argparse
import importlib
import socket

import uvicorn

from .app import create_app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--factory", required=True, help="pkg.mod:function returning an EpisodeService")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=0, help="0: pick a free port")
    p.add_argument("--address-file", default=None, help="write the service's http://host:port here once chosen")
    args = p.parse_args()
    module, _, name = args.factory.partition(":")
    service = getattr(importlib.import_module(module), name)()
    port = args.port
    if not port:
        with socket.socket() as s:
            s.bind(("", 0))
            port = s.getsockname()[1]
    address = f"http://{socket.gethostbyname(socket.gethostname())}:{port}"
    print(f"agentfly.serve: {address}", flush=True)
    if args.address_file:
        with open(args.address_file, "w") as f:
            f.write(address)
    uvicorn.run(create_app(service), host=args.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
