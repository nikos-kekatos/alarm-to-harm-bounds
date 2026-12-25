#!/usr/bin/env python3
"""Safe-mode trigger sink: receives verdicts and stamps t_c on arrival.

nats:   core NATS subscription lfc.v.>
fabric: JetStream durable push consumer on lfcv.> (ack after stamping)
Each verdict is appended (with t_c) to --out as one JSON line; the file is
flushed on every line.  In a deployment this callback would switch the AGC
to safe mode; here it records the instant the trigger would fire.
"""
import argparse
import asyncio
import json
import signal
import time

import nats


async def main(a):
    nc = await nats.connect(a.nats)
    out = open(a.out, "w")
    js = nc.jetstream() if a.transport == "fabric" else None

    async def cb(msg):
        t_c = time.time_ns()
        d = json.loads(msg.data)
        d["t_c"] = t_c
        out.write(json.dumps(d) + "\n"); out.flush()
        if js:
            await msg.ack()

    if js:
        for _ in range(60):
            try:
                await js.subscribe("lfcv.>", durable="sink", cb=cb, manual_ack=True)
                break
            except Exception:
                await asyncio.sleep(0.5)   # stream created by the monitor
    else:
        await nc.subscribe("lfc.v.>", cb=cb)
    await nc.flush()
    print("READY sink", flush=True)
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    await stop.wait()
    out.close()
    await nc.drain()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--transport", choices=["nats", "fabric"], default="nats")
    ap.add_argument("--nats", default="nats://lat-nats:4222")
    ap.add_argument("--out", required=True)
    asyncio.run(main(ap.parse_args()))
