"""
milan_prepare.py  --  builds milan_traffic.npz (real traffic for dpfrl_full.py)
===============================================================================
Run:   python milan_prepare.py            (download + prepare; can be stopped and restarted)
       python milan_prepare.py --check-official sms-call-internet-mi-2013-11-01.txt
                                          (compares one original Dataverse file with the copy)

Data: Telecom Italia, "Telecommunications - SMS, Call, Internet - MI", Harvard Dataverse,
2015, doi:10.7910/DVN/EGZHFV (ODbL); described in Barlacchi et al., Scientific Data 2,
150055 (2015). The daily files are read from a public copy in which the country-code
rows are already summed. Only the Internet activity is kept.

Method
  * 52 days, 1 Nov - 22 Dec 2013 (Christmas period left out), split in time order:
    37 training, 7 validation and 8 test days.
  * 10-min activity is re-binned to 15-min epochs (activity spread evenly inside a bin).
  * 20 clusters of 19 hexagonal cells (ISD 500 m) that do not overlap are drawn at random
    (fixed seed) among the 40% busiest squares of the grid. Seed s of the experiment
    uses cluster s. A square (235 m) belongs to the cell whose site is nearest.
  * The data are relative activity, not PRB load. Each cell is therefore scaled so that
    the 99th percentile of its TRAINING load is 0.70 (busy-hour dimensioning assumption);
    --peak 0.5 gives the sensitivity case of a less loaded network.
Requires: numpy, and dpfrl_full.py in the same folder.
"""
import argparse, datetime as dt, http.client, os, sys, time, urllib.request
import numpy as np
from dpfrl_full import hex_layout

URL = ("https://huggingface.co/datasets/GreatLove/CellularTrafficPrediction/resolve/main/"
       "sms-call-internet-mi/{}.csv")
DAY0 = dt.date(2013, 11, 1)
SPLIT = (37, 7, 8)
NDAYS = sum(SPLIT)
G, SQ = 100, 235.0               # 100 x 100 grid of 235 m squares, id 1..10000 row by row
N_CLUSTERS, TOP, MIN_DIST = 20, 0.40, 11.0
PEAK, PCT = 0.70, 99.0
EPOCH = dt.datetime(1970, 1, 1)


def parse(path, day):
    """One daily file (CSV copy or original tab-separated TXT) -> (144, 10000) activity."""
    out = np.zeros((144, G * G))
    start = dt.datetime.combine(day, dt.time())          # local midnight
    cache, rows, used, shift = {}, 0, 0, None
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
        tab = "\t" in first
        if tab:                                          # original: no header, epoch ms (UTC)
            c_id, c_t, c_v, sep = 0, 1, 7, "\t"
            fh.seek(0)
        else:
            sep = ","
            head = [h.strip().strip('"').lower() for h in first.split(",")]
            c_t = next(i for i, h in enumerate(head) if "time" in h or "date" in h)
            c_id = next(i for i, h in enumerate(head) if "square" in h or "cell" in h)
            c_v = next(i for i, h in enumerate(head) if "internet" in h)
        for line in fh:
            p = line.rstrip("\r\n").split(sep)
            rows += 1
            if len(p) <= c_v or not p[c_v]:
                continue
            ts = p[c_t]
            k = cache.get(ts)
            if k is None:
                if ts.strip('"').isdigit():
                    t = EPOCH + dt.timedelta(milliseconds=int(ts.strip('"')))
                else:
                    t = dt.datetime.fromisoformat(ts.strip('"')).replace(tzinfo=None)
                if shift is None:                        # UTC files start at 23:00 the day before
                    shift = dt.timedelta(hours=1 if t < start else 0)
                k = cache[ts] = int((t + shift - start).total_seconds() // 600)
            if 0 <= k < 144:
                v = float(p[c_v])
                if v == v:
                    out[k, int(float(p[c_id])) - 1] += v; used += 1
    if used < 500_000 or (out.sum(1) == 0).any():
        raise ValueError(f"{path}: incomplete file ({rows} rows, {used} used)")
    return out.astype(np.float32)


def download(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as fh:
        total, got, last = int(r.headers.get("Content-Length") or 0), 0, 0.0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b); got += len(b)
            if time.time() - last > 1:
                last = time.time()
                print(f"\r   {got / 1e6:6.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print("\r" + " " * 40 + "\r", end="")
    if total and got != total:
        raise IOError("connection closed early")


def get_days(folder):
    os.makedirs(folder, exist_ok=True)
    days, t_sum, n = [], 0.0, 0
    for i in range(NDAYS):
        day = DAY0 + dt.timedelta(days=i)
        f = os.path.join(folder, f"{day}.npy")
        if not os.path.exists(f):
            t0, tmp = time.time(), os.path.join(folder, "download.tmp")
            for attempt in range(1, 6):
                try:
                    download(URL.format(day), tmp)
                    a = parse(tmp, day)
                    break
                except (OSError, ValueError, http.client.HTTPException) as e:
                    print(f"\n   {day}: {e} (attempt {attempt} of 5)")
                    if attempt == 5:
                        sys.exit("Stopped. Check the connection and run the same command again; "
                                 "finished days are kept.")
                    time.sleep(10)
            with open(f + ".part", "wb") as fh:
                np.save(fh, a)
            os.replace(f + ".part", f); os.remove(tmp)
            t_sum += time.time() - t0; n += 1
            print(f"day {i + 1}/{NDAYS} {day} done; about {t_sum / n * (NDAYS - i - 1) / 60:.0f} min left", flush=True)
        days.append(np.load(f))
    return np.stack(days)                                # (days, 144, 10000)


def to_15min(x):
    fine = np.repeat(x, 2, axis=1) / 2                   # 5-min pieces
    d, _, s = fine.shape
    return fine.reshape(d, 96, 3, s).sum(2)


def build(act, out, peak=PEAK):
    n_tr = SPLIT[0]
    x = to_15min(act.astype(np.float64))
    mean = x[:n_tr].mean((0, 1))
    row, col = np.divmod(np.arange(G * G), G)
    xy_sq = np.stack([col, row], 1).astype(float)
    ok = (mean >= np.quantile(mean, 1 - TOP)) & (row >= 6) & (row < G - 6) & (col >= 6) & (col < G - 6)
    cand = np.flatnonzero(ok)
    rng = np.random.default_rng(2013)
    for _ in range(2000):                                # random non-overlapping centres
        pick = []
        for c in rng.permutation(cand):
            if all(np.hypot(*(xy_sq[c] - xy_sq[p])) >= MIN_DIST for p in pick):
                pick.append(int(c))
                if len(pick) == N_CLUSTERS:
                    break
        if len(pick) == N_CLUSTERS:
            break
    else:
        sys.exit("Could not place the clusters.")
    sites, _, _ = hex_layout(3, 500.0)                   # first 19 sites = the 2-ring cluster
    load = np.empty((N_CLUSTERS, NDAYS, 96, 19)); com = np.zeros((N_CLUSTERS, 19), bool); nsq = []
    wk = np.array([(DAY0 + dt.timedelta(days=i)).weekday() < 5 for i in range(n_tr)])
    for k, c in enumerate(pick):
        rel = (xy_sq - xy_sq[c]) * SQ
        near = np.argmin(np.linalg.norm(rel[:, None] - sites[None], axis=-1), 1)
        near[np.linalg.norm(rel, axis=1) > 1400] = 99
        for i in range(19):
            sq = np.flatnonzero(near == i); nsq.append(len(sq))
            y = x[:, :, sq].sum(2)
            y = y * peak / np.percentile(y[:n_tr], PCT)
            load[k, :, :, i] = np.clip(y, 0.01, 1.0)
            prof = y[:n_tr][wk].mean(0)                  # commercial = busier 09-17 than 18-23 h
            com[k, i] = prof[36:68].mean() > prof[72:92].mean()
    np.savez_compressed(out, load=load.astype(np.float32), is_com=com, split=np.array(SPLIT),
                        centre_square=np.array(pick) + 1)
    te = load[:, -SPLIT[2]:]
    night = np.r_[0:20, 88:96]
    print(f"\nSaved {out}: {N_CLUSTERS} clusters x {NDAYS} days x 96 epochs x 19 cells")
    print(f"  squares per cell: {min(nsq)}-{max(nsq)}; commercial cells: {100 * com.mean():.0f}%")
    print(f"  mean load: train {load[:, :n_tr].mean():.3f}, test {te.mean():.3f}; "
          f"test night {te[:, :, night].mean():.3f}, test 09-17 h {te[:, :, 36:68].mean():.3f}")
    print(f"  test epochs above 0.70: {100 * (te > 0.7).mean():.1f}%, clipped at 1: {100 * (te >= 1).mean():.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="milan_days")
    ap.add_argument("--out", default="milan_traffic.npz")
    ap.add_argument("--peak", type=float, default=PEAK, help="busy-hour load of every cell (default 0.70)")
    ap.add_argument("--check-official", default=None, metavar="FILE")
    a = ap.parse_args()
    if a.check_official:
        day = dt.date.fromisoformat(os.path.basename(a.check_official)[-14:-4])
        o, c = parse(a.check_official, day), np.load(os.path.join(a.folder, f"{day}.npy"))
        print(f"{day}: total original {o.sum():.1f}, copy {c.sum():.1f}, largest difference {abs(o - c).max():.4f}")
    else:
        build(get_days(a.folder), a.out, a.peak)
        print(f"Finished: {a.out}")
