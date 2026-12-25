#!/usr/bin/env python3
"""Monitor node: broker -> RV engine (persistent online process) -> verdicts.

Engines (same invocation style as hierarchical-rv-rtlola/correlator_monitor.py):
  rtlola   one `rtlola-cli monitor --online --stdin` process, CSV rows, spec specs/lfc.lola
  monpoly  one `monpoly` process per property (as correlator_monitor does), specs/m_*.mfotl
  tessla   one `tessla interpreter` process (TeSSLa 2.1), spec specs/lfc.tessla

--close tick: after each sample, write an empty time-point (MonPoly '@ts+1') or a
'tick' event (TeSSLa) so the engine closes the sample's time-point at once.
Without it both engines hold a time-point open until the next input arrives
(one-event lookahead).  RTLola emits per event and ignores --close.

Transports:
  nats    core NATS subject lfc.s.<sid> in, lfc.v.<mon> out
  fabric  JetStream (RV-Fabric gateway->backend leg): durable push consumer on
          lfc.s.> with manual ack after the engine write; verdicts published to
          JetStream lfcv.<mon> with publish-ack.

Sample payload: "sid,seq,f1,ace1,ptie,t_a_ns".  Every violating sample yields
one verdict message: JSON {mon, key, t_a, t_recv, t_feed, t_b}, key = sid*1e6+seq.
t_recv: message handed to the monitor callback; t_feed: engine stdin write
returned; t_b: verdict line read from the engine's stdout.
"""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time

import nats

SPEC = "/lat/specs"
MONS = ["m_f005", "m_f010", "m_ace005", "m_ptie002"]
now = time.time_ns


class Engine:
    def __init__(self, on_verdict, close):
        self.on_verdict = on_verdict
        self.close = close
        self.ts = 0
        self.t0 = time.monotonic_ns()

    def _ts(self):
        # strictly increasing integer microseconds (2 per sample: sample, tick)
        t = (time.monotonic_ns() - self.t0) // 1000
        self.ts = max(self.ts + 2, t)
        return self.ts

    def _reader(self, proc, rx, name):
        for line in iter(proc.stdout.readline, b""):
            t_b = now()
            m = rx.search(line.decode(errors="replace"))
            if m:
                mon = name or m.group("mon")
                self.on_verdict(mon, int(m.group("key")), t_b)

    @staticmethod
    def _stderr(proc, tag):
        for line in iter(proc.stderr.readline, b""):
            sys.stderr.write(f"[{tag}] {line.decode(errors='replace')}")


class RTLola(Engine):
    RX = re.compile(r"\[Output\]\[(?P<mon>m_\w+)\]\[Value\] = (?P<key>\d+)")

    def __init__(self, on_verdict, close):
        super().__init__(on_verdict, close)
        self.p = subprocess.Popen(["stdbuf", "-oL", "-eL", "rtlola-cli", "monitor", "--online",
                                   "--stdin", "--verbosity", "outputs", f"{SPEC}/lfc.lola"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.p.stdin.write(b"sid,seq,f1,ace1,ptie\n"); self.p.stdin.flush()
        threading.Thread(target=self._reader, args=(self.p, self.RX, None), daemon=True).start()
        threading.Thread(target=self._stderr, args=(self.p, "rtlola"), daemon=True).start()

    def feed(self, sid, seq, f1, ace1, ptie):
        self.p.stdin.write(f"{sid},{seq},{f1},{ace1},{ptie}\n".encode()); self.p.stdin.flush()


class MonPoly(Engine):
    RX = re.compile(r"^@\d+\. \(time point \d+\): \((?P<sid>\d+),(?P<seq>\d+),")

    def __init__(self, on_verdict, close):
        super().__init__(on_verdict, close)
        self.ps = {}
        for mon in MONS:
            p = subprocess.Popen(["monpoly", "-sig", f"{SPEC}/lfc.sig", "-formula", f"{SPEC}/{mon}.mfotl"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.ps[mon] = p
            threading.Thread(target=self._reader_mp, args=(p, mon), daemon=True).start()
            threading.Thread(target=self._stderr, args=(p, f"monpoly-{mon}"), daemon=True).start()

    def _reader_mp(self, proc, mon):
        for line in iter(proc.stdout.readline, b""):
            t_b = now()
            m = self.RX.search(line.decode(errors="replace"))
            if m:
                self.on_verdict(mon, int(m.group("sid")) * 1000000 + int(m.group("seq")), t_b)

    def feed(self, sid, seq, f1, ace1, ptie):
        ts = self._ts()
        line = f"@{ts} s({sid},{seq},{f1},{ace1},{ptie})\n"
        if self.close:
            line += f"@{ts + 1}\n"
        b = line.encode()
        for p in self.ps.values():
            p.stdin.write(b); p.stdin.flush()


def _tf(v):  # TeSSLa trace syntax for a negative float literal is '-.x'
    return "-." + v[1:] if v.startswith("-") else v


class TeSSLa(Engine):
    RX = re.compile(r"^\d+: (?P<mon>m_\w+) = (?P<key>\d+)")

    def __init__(self, on_verdict, close):
        super().__init__(on_verdict, close)
        self.p = subprocess.Popen(["tessla", "interpreter", f"{SPEC}/lfc.tessla"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=self._reader, args=(self.p, self.RX, None), daemon=True).start()
        threading.Thread(target=self._stderr, args=(self.p, "tessla"), daemon=True).start()

    def feed(self, sid, seq, f1, ace1, ptie):
        ts = self._ts()
        s = (f"{ts}: key = {sid * 1000000 + seq}\n{ts}: f1 = {_tf(f1)}\n"
             f"{ts}: ace1 = {_tf(ace1)}\n{ts}: ptie = {_tf(ptie)}\n")
        if self.close:
            s += f"{ts + 1}: tick\n"
        self.p.stdin.write(s.encode()); self.p.stdin.flush()


ENGINES = {"rtlola": RTLola, "monpoly": MonPoly, "tessla": TeSSLa}


async def main(a):
    loop = asyncio.get_running_loop()
    nc = await nats.connect(a.nats, max_reconnect_attempts=-1)
    js = nc.jetstream() if a.transport == "fabric" else None
    meta = {}            # key -> (t_a, t_recv, t_feed) for verdict annotation
    nfed = [0]

    async def emit(mon, key, t_b):
        t_a, t_recv, t_feed = meta.get(key, (None, None, None))
        body = json.dumps(dict(mon=mon, key=key, t_a=t_a, t_recv=t_recv, t_feed=t_feed, t_b=t_b)).encode()
        if js:
            await js.publish(f"lfcv.{mon}", body)
        else:
            await nc.publish(f"lfc.v.{mon}", body)

    def on_verdict(mon, key, t_b):
        loop.call_soon_threadsafe(lambda: loop.create_task(emit(mon, key, t_b)))

    eng = ENGINES[a.engine](on_verdict, a.close == "tick")

    async def handle(msg):
        t_recv = now()
        sid, seq, f1, ace1, ptie, t_a = msg.data.decode().split(",")
        sid, seq = int(sid), int(seq)
        eng.feed(sid, seq, f1, ace1, ptie)
        t_feed = now()
        if sid == 0:
            meta[sid * 1000000 + seq] = (int(t_a), t_recv, t_feed)
        nfed[0] += 1
        if js:
            await msg.ack()

    if js:
        for name, subj in (("LFC", ["lfc.s.>"]), ("LFCV", ["lfcv.>"])):
            try:
                await js.add_stream(name=name, subjects=subj)
            except Exception as e:
                print("add_stream", name, e, flush=True)
        await js.subscribe("lfc.s.>", durable="mon", cb=handle, manual_ack=True,
                           pending_msgs_limit=-1, pending_bytes_limit=-1)
    else:
        await nc.subscribe("lfc.s.>", cb=handle, pending_msgs_limit=-1, pending_bytes_limit=-1)
    await nc.flush()
    print(f"READY engine={a.engine} transport={a.transport} close={a.close}", flush=True)
    while True:
        await asyncio.sleep(5)
        print(f"fed {nfed[0]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=ENGINES, required=True)
    ap.add_argument("--transport", choices=["nats", "fabric"], default="nats")
    ap.add_argument("--close", choices=["tick", "none"], default="tick")
    ap.add_argument("--nats", default="nats://lat-nats:4222")
    asyncio.run(main(ap.parse_args()))
