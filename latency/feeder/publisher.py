#!/usr/bin/env python3
"""Paced publisher of the feeder temperature samples (core NATS). Payload: "sid,seq,tmax,t_a_ns".

target: the feeders of plan.py. bg: --streams feeders (sid from 1000) every 2 s, 30 to 50 C, in batches of 5 ms.
"""
import argparse, asyncio, json, os, random, signal, sys, time
import nats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402


async def target(a, nc):
    eps = json.load(open(a.trace))["episodes"]
    ev = sorted((plan.DT * (k + sid / plan.STREAMS), sid, k, v) for sid in range(plan.STREAMS)
                for k, (v, _, _) in enumerate(plan.stream(sid, eps, a.n)))
    print(f"plan: {plan.STREAMS} feeders, {len(ev)} samples, {plan.STREAMS * a.n} alarms, {ev[-1][0]:.0f} s", flush=True)
    log = open(a.log, "w"); t0 = time.monotonic() + 0.5
    for t, sid, k, v in ev:
        d = t0 + t - time.monotonic()
        if d > 0: await asyncio.sleep(d)
        t_a = time.time_ns()
        await nc.publish(f"lfc.s.{sid}", f"{sid},{k},{v},{t_a}".encode())
        log.write(json.dumps(dict(sid=sid, seq=k, t_a=t_a)) + "\n")
    log.close()


async def background(a, nc):
    rng = random.Random(1); stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    per = max(1, round(a.streams * 0.005 / plan.DT)); t0 = time.monotonic(); i = k = 0
    while not stop.is_set():
        d = t0 + k * 0.005 - time.monotonic()
        if d > 0: await asyncio.sleep(d)
        for _ in range(per):
            await nc.publish("lfc.s.bg", f"{1000 + i % a.streams},{i // a.streams},{rng.uniform(30, 50):.9f},{time.time_ns()}".encode())
            i += 1
        k += 1
    print(json.dumps(dict(bg_sent=i, rate=round(i / (time.monotonic() - t0), 1))), flush=True)


async def main(a):
    nc = await nats.connect("nats://lat-nats:4222")
    await (target if a.mode == "target" else background)(a, nc)
    await nc.flush(); await nc.close()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["target", "bg"], default="target"); p.add_argument("--trace", default="/lat/feeder/episodes.json")
    p.add_argument("--log"); p.add_argument("--n", type=int, default=29); p.add_argument("--streams", type=int, default=4000)
    asyncio.run(main(p.parse_args()))
