#!/usr/bin/env python3
"""Monitor node for the feeder temperature monitor. Same engine processes, reading loops and verdict path as ../monitor.py
(core NATS, explicit completion of each sample for MonPoly and TeSSLa), with the specifications in feeder/specs."""
import argparse, asyncio, json, os, re, subprocess, sys, threading
import nats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import monitor as M  # noqa: E402
SPEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs")
CMD = {"rtlola": ["stdbuf", "-oL", "-eL", "rtlola-cli", "monitor", "--online", "--stdin", "--verbosity", "outputs", f"{SPEC}/feeder.lola"],
       "monpoly": ["monpoly", "-sig", f"{SPEC}/feeder.sig", "-formula", f"{SPEC}/m_t65.mfotl"],
       "tessla": ["tessla", "interpreter", f"{SPEC}/feeder.tessla"]}


class Node(M.Engine):
    def __init__(self, engine, on_verdict):
        super().__init__(on_verdict, True); self.engine = engine
        self.p = subprocess.Popen(CMD[engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if engine == "rtlola": self.p.stdin.write(b"sid,seq,tmax\n"); self.p.stdin.flush()
        read = (lambda: M.MonPoly._reader_mp(self, self.p, "m_t65")) if engine == "monpoly" else \
               (lambda: self._reader(self.p, (M.RTLola if engine == "rtlola" else M.TeSSLa).RX, None))
        self.RX = re.compile(r"^@\d+\. \(time point \d+\): \((?P<sid>\d+),(?P<seq>\d+)\)")  # m_t65 has two free variables
        threading.Thread(target=read, daemon=True).start()
        threading.Thread(target=self._stderr, args=(self.p, engine), daemon=True).start()

    def feed(self, sid, seq, v):
        if self.engine == "rtlola": s = f"{sid},{seq},{v}\n"
        else:
            ts = self._ts()
            s = f"@{ts} s({sid},{seq},{v})\n@{ts + 1}\n" if self.engine == "monpoly" else \
                f"{ts}: key = {sid * 1000000 + seq}\n{ts}: tmax = {v}\n{ts + 1}: tick\n"
        self.p.stdin.write(s.encode()); self.p.stdin.flush()


async def main(a):
    loop = asyncio.get_running_loop(); nc = await nats.connect("nats://lat-nats:4222", max_reconnect_attempts=-1); meta = {}

    async def emit(mon, key, t_b):
        t = meta.get(key, (None,) * 3)
        await nc.publish(f"lfc.v.{mon}", json.dumps(dict(mon=mon, key=key, t_a=t[0], t_recv=t[1], t_feed=t[2], t_b=t_b)).encode())
    node = Node(a.engine, lambda mon, key, t_b: loop.call_soon_threadsafe(lambda: loop.create_task(emit(mon, key, t_b))))

    async def handle(msg):
        t_recv = M.now(); sid, seq, v, t_a = msg.data.decode().split(","); sid, seq = int(sid), int(seq)
        node.feed(sid, seq, v)
        if sid < 1000: meta[sid * 1000000 + seq] = (int(t_a), t_recv, M.now())
    await nc.subscribe("lfc.s.>", cb=handle, pending_msgs_limit=-1, pending_bytes_limit=-1)
    await nc.flush(); print(f"READY engine={a.engine}", flush=True)
    while True: await asyncio.sleep(5)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--engine", choices=CMD, required=True); asyncio.run(main(p.parse_args()))
