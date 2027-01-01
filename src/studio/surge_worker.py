"""Plays parts with Surge XT, in a process of its own. surge.py starts it in the Python environment that surge/setup.sh made,
which has surgepy and NumPy but nothing of the studio.

stdin: a list of jobs. Each of them is
       {"patch": file, "seed": number, "position": of the first sample in beats, "set": {name: value}, "sync": [name],
        "mod": [(source, name, depth)], "out": file, "blocks": length, "events": [(block, kind, a, b), ...]}
The samples go into the file as (2, n) for NumPy. Without events, the parameters of the patch do as JSON. Surge prints its own
complaints to stdout.
"""
import difflib
import json
import sys

import numpy as np
import surgepy

SR, BLOCK = 48000, 32
SLOTS = "a1 a2 b1 b2 s1 s2 g1 g2 a3 a4 b3 b4 s3 s4 g3 g4".split()


def names(synth):
    """-> {name: parameter}, like a.osc1.pitch, a.filter1.cutoff, a.aeg.a, b.lfo3.rate, a.slfo1.rate, fx.g1.type, volume"""
    out = {}

    def walk(prefix, v):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(f"{prefix}.{k}", x)
        elif isinstance(v, list):               # p, the parameters that depend on the type, and send_level
            for i, x in enumerate(v, 1):
                out[f"{prefix}{i}"] = x
        else:
            out[prefix] = v

    patch = synth.getPatch()
    for s, scene in zip("ab", patch.pop("scene")):
        rows = {"osc": ("osc1", "osc2", "osc3"), "filterunit": ("filter1", "filter2"), "adsr": ("aeg", "feg"),
                "lfo": [f"{kind}{i}" for kind in ("lfo", "slfo") for i in range(1, 7)]}
        for key, labels in rows.items():
            for label, v in zip(labels, scene.pop(key), strict=True):
                walk(f"{s}.{label}", v)
        walk(f"{s}.shaper", scene.pop("wsunit"))
        walk(s, scene)
    for label, v in zip(SLOTS, patch.pop("fx"), strict=True):
        walk(f"fx.{label}", v)
    return out | patch


class Player:
    def __init__(self, job):
        self.synth = s = surgepy.createSurge(SR, job["seed"])
        if s.getBlockSize() != BLOCK or not s.loadPatch(job["patch"]):
            sys.exit("the patch cannot be loaded")
        self.params = names(s)

    def param(self, name):
        if name not in self.params:
            close = difflib.get_close_matches(name, self.params, 4, 0.4)
            sys.exit(f"there is no parameter {name!r}" + (f"; close to it: {', '.join(close)}" if close else ""))
        return self.params[name]

    def set(self, name, value):
        s, p = self.synth, self.param(name)
        low, high = s.getParamMin(p), s.getParamMax(p)
        if not low - 1e-4 <= value <= high + 1e-4:
            sys.exit(f"{name} goes from {low:g} to {high:g}, not to {value:g}")
        s.setParamVal(p, value)

    def prepare(self, job):
        s = self.synth
        types = {k: v for k, v in job["set"].items() if k.endswith(".type")}
        for name, value in types.items():
            self.set(name, value)
        s.process()                             # new types take effect in the next block, and bring their own parameters
        self.params = names(s)
        for name in job["sync"]:
            if not s.canTempoSync(self.param(name)):
                sys.exit(f"{name} cannot follow the tempo")
            s.setTempoSync(self.param(name), True)
        for name, value in job["set"].items():
            if name not in types:
                self.set(name, value)
        for source, name, depth in job["mod"]:
            number = getattr(surgepy.constants, f"ms_{source}", None)
            if number is None or not s.isValidModulation(self.param(name), s.getModSource(number)):
                sys.exit(f"{source!r} cannot modulate {name}")
            s.setModDepth01(self.param(name), s.getModSource(number), depth)

    def play(self, job):
        s, n = self.synth, job["blocks"]
        out, now = s.createMultiBlock(n), 0
        s.songPosition = job["position"]
        for block, kind, a, b in job["events"] + [(n, "end", 0, 0)]:
            block = min(block, n)
            if block > now:
                s.processMultiBlock(out, now, block - now)
                now = block
            if kind == "on":
                s.playNote(0, a, b, 0)
            elif kind == "off":
                s.releaseNote(0, a, 0)
            elif kind == "bend":
                s.pitchBend(0, max(-8192, min(8191, a)))
            elif kind == "cc":
                s.channelController(0, a, b)
            elif kind == "tempo":
                s.tempo = a
            elif kind == "move":
                self.set(a, b)
        with open(job["out"], "wb") as f:       # np.save adds an ending to a name
            np.save(f, out)

    def describe(self, job):
        s = self.synth
        rows = {k: dict(label=p.getName(), value=s.getParamVal(p), low=s.getParamMin(p), high=s.getParamMax(p),
                        shown=s.getParamDisplay(p)) for k, p in self.params.items()}
        with open(job["out"], "w") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    for task in json.load(sys.stdin):
        player = Player(task)
        player.prepare(task)
        (player.play if "events" in task else player.describe)(task)
