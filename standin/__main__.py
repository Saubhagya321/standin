import logging

import uvicorn

from . import config
from .server import create_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # it would log full request URLs
s = config.load()
if s.server == "one":  # in the cluster this would leave the way in lying around in the container logs; cluster.ps1 shows it instead
    print(f"\n  Open http://localhost:{s.port}/#token={s.token}\n", flush=True)
uvicorn.run(create_app(s), host=s.host, port=s.port, log_level="warning", ws_max_size=1_000_000)
