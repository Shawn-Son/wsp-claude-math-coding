"""Rebuild every table and figure from the session list.

    python -m analysis.run_all                     # everything except the GPU-free but slow steps marked heavy
    python -m analysis.run_all --heavy             # also checkpoint hashing/reconstruction and the C3 teacher forcing
    python -m analysis.run_all --only outcomes process

Adding a repeat-2 session = one line in analysis/sessions.json, then rerun. Steps that need new qualitative input
(readings, adjudication, claim mapping) use what exists and skip what does not. The blind error sample
(results/qualitative/errors/items-*.json) is fixed once labelled and is not redrawn here.
"""
import argparse
import time

from . import config

STEPS = ["samples", "integrity", "outcomes", "process", "examples", "timeline", "practice", "anatomy", "mechanism",
         "agreement", "closing", "claims", "synthesis", "effort", "convergence", "verify", "rounds"]
HEAVY = {"mechanism"}


def step(name, heavy):
    from . import (agreement, anatomy, convergence, effort, integrity, load, outcomes, practice, process, sampling,
                   timeline, verify)
    if name == "samples":
        load.samples(rebuild=True)
    elif name == "integrity":
        errors = integrity.run_all(heavy=heavy)
        if errors:
            raise SystemExit("integrity failed:\n" + "\n".join(errors))
    elif name == "outcomes":
        outcomes.run()
    elif name == "process":
        process.run()
    elif name == "examples":
        sampling.examples()
    elif name == "timeline":
        timeline.run()
    elif name == "practice":
        practice.run()
    elif name == "anatomy":
        anatomy.run()
    elif name == "mechanism":
        from . import mechanism
        mechanism.run()
    elif name == "agreement":
        agreement.run()
    elif name == "closing":
        from . import closing
        closing.run()
    elif name == "claims":
        from . import claims
        claims.run()
    elif name == "synthesis":
        from . import synthesis
        synthesis.run()
    elif name == "effort":
        effort.run()
    elif name == "convergence":
        convergence.convergence()
    elif name == "verify":
        if (config.OUT / "reimpl").exists():
            verify.compare()
    elif name == "rounds":
        from . import rounds
        rounds.run()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=STEPS)
    ap.add_argument("--skip", nargs="*", default=[], choices=STEPS)
    ap.add_argument("--heavy", action="store_true")
    a = ap.parse_args(argv)
    todo = [s for s in (a.only or STEPS) if s not in a.skip and (a.heavy or a.only or s not in HEAVY)]
    print(f"sessions: {[s.name for s in config.SESSIONS]}\nout: {config.OUT}")
    for s in todo:
        t = time.time()
        step(s, a.heavy)
        print(f"{s:12s} done in {time.time() - t:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
