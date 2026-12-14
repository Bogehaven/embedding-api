"""`python -m embedding_api` / `embedding-api`: run the server with production defaults.

One worker per process on purpose: every worker would load its own 2.2 GB copy of the model.
Scale out with more replicas (containers) behind a load balancer instead.
"""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "embedding_api.main:create_app",
        factory=True,
        host=os.environ.get("HOST", "0.0.0.0"),  # noqa: S104 - container entrypoint
        port=int(os.environ.get("PORT", "8000")),
        log_config=None,  # our JSON logging is configured in create_app
        timeout_graceful_shutdown=30,
        proxy_headers=True,
    )


if __name__ == "__main__":
    main()
