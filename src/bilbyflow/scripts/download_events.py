#!/usr/bin/env python
"""
download_events.py -- downloads what reweight_real needs for real events.

Needs gwpy + gwosc (and an internet connection).

    bilbyflow-download-events --config <model_dir>/config.yaml \\
        --events GW150914 GW170814

For each event this writes:

    {outdir}/{event}_H1.npy, {event}_L1.npy       strain around the merger
    {outdir}/{event}_gps.npy                      merger GPS time
    {noise-outdir}/{era}/{event}_H1_noise.npy     noise near the event, used
    {noise-outdir}/{era}/{event}_L1_noise.npy     to estimate its PSD

and, with --pe-dir, the published posterior samples (GWTC-2.1 / GWTC-3):

    {pe-dir}/{event}/<file from Zenodo>.h5

The posterior samples are complteely optional. reweight_real only uses them to overlay
the published result on its plots for comparison/checks.

Then:

    bilbyflow-reweight-real <model_dir> [<pe-dir>] \\
        --data-dir {outdir} --noise-data-dir {noise-outdir} --events ...

Notes
  * --config takes sampling_frequency and duration from the model's config,
    so the files match the model. Without it, you gotta give --sr and --duration.
  * Strain and noise files are np.array([t0, dt, strain], dtype=object),
    saved raw (no filtering). Data is fetched at 4096 Hz and resampled.
  * The strain file only needs to cover the analysis segment. --pad seconds
    are added each side so the resampling edges fall outside it.
  * Files that already exist are skipped (--overwrite to replace them), so
    after a failed request it is safe to run the same command again.
  * Events outside O1-O3b still download, but their noise is unlike anything
    the paper model was trained on.

The noise download is the same code as `bilbyflow-download-noise --events`.
"""

import argparse
import json
import os
import shutil
import types
import urllib.request

import numpy as np

from bilbyflow.scripts.download_noise import (
    MIN_WELCH_WINDOW, _save, check, era_of_gps, fetch, noise_for_events)

# published posterior samples
ZENODO_RECORDS = [
    ("GWTC-2.1", 6513631),   # O1 + O2 + O3a
    ("GWTC-3",   8177023),   # O3b
]
CHUNK = 2**20 # number of nytes in 1 MiB

#####################
# strain
##########################################


def strain_for_event(name, outdir, sr, duration, pad, overwrite=False):
    """Save H1/L1 strain covering [gps - duration/2, gps + duration/2] and
    the GPS time. Returns the GPS time, or None if the event failed."""
    from gwosc.datasets import event_gps


    try:
        gps = float(event_gps(name))
    except Exception as e:
        print(f"{name}: no GPS time from GWOSC ({e})")
        return None


    print(f"{name}: {gps:.1f} ({era_of_gps(gps)})")

    half = duration / 2.0
    ok = True


    for det in ("H1", "L1"):
        out = os.path.join(outdir, f"{name}_{det}.npy")


        if os.path.exists(out) and not overwrite:
            print(f"  {det}: have it")
            continue


        # full padding first. With a smaller window if there's a gap nearby
        for p in dict.fromkeys((float(pad), 4.0, 1.0)):

            try:
                ts = fetch(det, gps - half - p, gps + half + p, sr)
            except Exception as e:
                print(f"  {det}: +/-{half + p:.0f}s failed ({e})")
                continue


            bad = check(ts, sr, duration)


            if bad:
                print(f"  {det}: +/-{half + p:.0f}s no good ({bad})")
                continue


            _save(ts, out)

            print(f"  {det}: {len(ts.value) / sr:.0f}s -> {out}")

            break
        else:


            print(f"  {name} {det}: FAILED, no usable strain at the merger")
            ok = False


    if not ok:
        return None

    
    np.save(os.path.join(outdir, f"{name}_gps.npy"), np.array([gps]))

    return gps

#####################
#  published posterior samples 
##########################################


def zenodo_file_list(record_id):
    url = f"https://zenodo.org/api/records/{record_id}"

    with urllib.request.urlopen(url, timeout=60) as r:
        data = json.loads(r.read().decode())

    
    return [dict(
        key=f.get("key", ""), 
        size=int(f.get("size", 0) or 0),
        url=(f.get("links", {}) or {}).get("self"))
            for f in data.get("files", [])]


def find_pe_file(event, catalogs, distance_prior):
    """(catalog name, file) for the event's PE release. (None, None) if
    there is none, ("ambiguous", None) if a short name matches several."""


    want = f"_{distance_prior}.h5"


    for cat, files in catalogs:

        hits = [f for f in files if event in f["key"] and f["key"].endswith(want)]

        if len(hits) > 1:
            # GW190521 also matches GW190521_074359: take the exact name
            hits = [f for f in hits if f"{event}_PEDataRelease" in f["key"]]


            if len(hits) != 1:
                return "ambiguous", None
            
        if len(hits) == 1:
            return cat, hits[0]
        
    return None, None


def pe_samples_for_events(events, pe_dir, distance_prior="nocosmo",
                          overwrite=False):
    """Download the published posterior file for each event. Returns the
    set of events that have one afterwards."""


    catalogs = []

    for cat, rec in ZENODO_RECORDS:
    
        try:
            catalogs.append((cat, zenodo_file_list(rec)))
        except Exception as e:
            print(f"  could not list Zenodo record {rec} ({cat}): {e}")

    
    if not catalogs:
        print("  no Zenodo record reachable. skipping posterior samples")
        return set()


    have = set()
    for event in events:

        cat, f = find_pe_file(event, catalogs, distance_prior)

        if f is None:
            print(f"  {event}: more than one match, give the full name "
                  f"(e.g. GW190521_074359)" if cat == "ambiguous" else
                  f"  {event}: no published {distance_prior} samples found")
            continue


        out = os.path.join(pe_dir, event, f["key"])
        if os.path.exists(out) and not overwrite:
            print(f"  {event}: have {f['key']}")
            have.add(event)
            continue



        os.makedirs(os.path.dirname(out), exist_ok=True)

        print(f"  {event}: {f['key']} ({f['size'] / 1e6:.0f} MB, {cat})")


        try:
            tmp = out + ".part"

            with urllib.request.urlopen(f["url"], timeout=120) as r, \
                    open(tmp, "wb") as fh:
                shutil.copyfileobj(r, fh, CHUNK)
            
            shutil.move(tmp, out)
            have.add(event)

        except Exception as e:
            print(f"  {event}: download failed ({e})")
    
    return have


# ---- command line ----

def main():
    p = argparse.ArgumentParser(
        description="Download strain, noise and (optionally) published "
                    "posterior samples for real GW events.")
    
    p.add_argument("--events", nargs="+", required=True,
                   help="GWOSC event names, e.g. GW150914 GW190521_074359")
    
    p.add_argument("--config", default=None,
                   help="the model's config.yaml: takes sampling_frequency "
                        "and duration from it")
    
    p.add_argument("--outdir", default="gwosc_data",
                   help="strain files go here (default: gwosc_data)")
    
    p.add_argument("--noise-outdir", default="noise_data",
                   help="noise files go in <era>/ folders under here "
                        "(default: noise_data)")
    
    p.add_argument("--pe-dir", default=None,
                   help="also download published posterior samples to here")
    
    p.add_argument("--distance-prior", choices=["nocosmo", "cosmo"],
                   default="nocosmo",
                   help="which published sample file (default: nocosmo)")
    
    p.add_argument("--sr", type=int, default=None, help="set by --config")


    p.add_argument("--duration", type=float, default=None,
                   help="set by --config")
    
    p.add_argument("--pad", type=float, default=16.0,
                   help="seconds of strain kept each side of the analysis "
                        "segment (default 16)")
    
    p.add_argument("--noise-length", type=float, default=1024.0,
                   help="seconds of noise per detector for the PSD "
                        "(default 1024)")
    
    p.add_argument("--gap", type=float, default=16.0,
                   help="keep the noise this far from the merger (default 16)")
    
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()






    sr, duration = args.sr, args.duration


    if args.config:
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f)


        sr = int(cfg["sampling_frequency"])
        duration = float(cfg["duration"])
        print(f"from config: {sr} Hz, {duration:g} s segments")



    if sr is None or duration is None:
        p.error("give --config, or both --sr and --duration")



    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.noise_outdir, exist_ok=True)



    print("\n== strain ==")
    gps = {e: strain_for_event(e, args.outdir, sr, duration, args.pad,
                               overwrite=args.overwrite)
           for e in args.events}
    
    got_strain = [e for e in args.events if gps[e] is not None]

    print("\n== noise ==")
    if got_strain:

        noise_args = types.SimpleNamespace(
            noise_outdir=args.noise_outdir, gap=args.gap,
            length=args.noise_length, overwrite=args.overwrite, dry_run=False)
        
        noise_for_events(got_strain, noise_args, sr,
                         max(MIN_WELCH_WINDOW, duration))

    def has_noise(e):

        era = era_of_gps(gps[e])

        return all(os.path.exists(os.path.join(
            args.noise_outdir, era, f"{e}_{d}_noise.npy")) for d in ("H1", "L1"))



    got_pe = set()
    if args.pe_dir:
        print("\n== published posterior samples ==")
        got_pe = pe_samples_for_events(
            got_strain, args.pe_dir, args.distance_prior, args.overwrite)

    print(f"\n{'event':<24} {'strain':>7} {'noise':>6}"
          + (f" {'samples':>8}" if args.pe_dir else ""))

    
    ready = []
    for e in args.events:

        s = gps[e] is not None
        n = s and has_noise(e)

        if s and n:
            ready.append(e)

        row = f"{e:<24} {'ok' if s else 'FAILED':>7} {'ok' if n else 'FAILED':>6}"

        if args.pe_dir:
            row += f" {'ok' if e in got_pe else '-':>8}"

        print(row)



    if ready:

        print(f"\n{len(ready)}/{len(args.events)} events ready. Next:\n"
              f"  bilbyflow-reweight-real <model_dir>"
              f"{' ' + args.pe_dir if args.pe_dir else ''} \\\n"
              f"      --data-dir {args.outdir} "
              f"--noise-data-dir {args.noise_outdir} \\\n"
              f"      --events {' '.join(ready)}")
        
    else:
        print("\nNo event has both strain and noise. Run/Try the same command again."
              "GWOSC requests sometimes time out.")


if __name__ == "__main__":
    main()