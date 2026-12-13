"""
primagaz_utils.py - shared helpers for the WS6 and WS8 notebooks (notebooks/ws6_ocr, notebooks/ws8_benchmark).
Lives in <project>/notebooks/; the notebooks add that folder to sys.path.

Contents
  paths      : get_root, find_file, session_start
  ground truth: load_gt
  tracking   : box_features, track_events, classify_colour
  alignment  : estimate_lag, match_events, align      (xlsx rows  <->  video tracks)
  OCR        : make_variants, parse_text, vote_tare, vote_year, parse_rows, bottle_table
  scoring    : evaluate_bottles
"""
from __future__ import annotations
import json, os, re
from pathlib import Path
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------
def get_root() -> Path:
    """Project folder = first parent that contains requirements.txt (or .git). Works from any notebook sub-folder."""
    here = Path.cwd()
    for p in [here, *here.parents]:
        if (p / "requirements.txt").exists() or (p / ".git").exists():
            return p
    return here


_SKIP = {".git", ".venv", "venv", "node_modules", "site-packages", "__pycache__", ".ipynb_checkpoints"}
_FIND_CACHE: dict = {}


def find_session_file(session: str, kind: str, root: Path | None = None, cam: str | None = None) -> Path | None:
    """Video or ground-truth file of a recording, tolerant to the naming of the test set:
    13_44_front_cropped.mp4 / 13_32_test_front_cropped.mp4, 13_44_ground_truth_ai_app.xlsx / 13_32_test_ground_truth_ai_applications.xlsx"""
    root = Path(root or get_root())
    pats = ([f"{session}_{cam}_cropped.mp4", f"{session}_test_{cam}_cropped.mp4", f"{session}_{cam}_cropped.MP4",
             f"{session}_{cam}.MP4", f"{session}_{cam}.mp4"] if kind == "video"
            else [f"{session}_ground_truth_ai_app.xlsx", f"{session}_test_ground_truth_ai_applications.xlsx",
                  f"{session}_ground_truth_ai_applications.xlsx", f"{session}_test_ground_truth_ai_app.xlsx"])
    for name in pats:
        hit = find_file(name, root)
        if hit is not None:
            return hit
    return None


def find_file(name: str, root: Path | None = None) -> Path | None:
    """Find a file by name anywhere below root (skips .venv/.git...). Returns None if not found."""
    root = Path(root or get_root())
    key = (str(root), name)
    if key not in _FIND_CACHE:
        hit = None
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in _SKIP]
            if name in fns:
                hit = Path(dp) / name
                break
        _FIND_CACHE[key] = hit
    return _FIND_CACHE[key]


def session_start(session: str) -> pd.Timestamp:
    """'14_43' -> 2025-03-26 14:43:00 (all recordings were made on 26 March 2025)."""
    hh, mm = session.split("_")[:2]
    return pd.Timestamp(f"2025-03-26 {hh}:{mm}:00")


# ----------------------------------------------------------------------------
# ground truth (xlsx)
# ----------------------------------------------------------------------------
def _num(x):
    """'10,7?' -> (10.7, True)   '15.4' -> (15.4, False)   '?' -> (nan, True)"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan, False
    s = str(x).strip().replace(",", ".")
    unc = "?" in s
    s = s.replace("?", "").strip()
    try:
        return float(s), unc
    except ValueError:
        return np.nan, unc


def load_gt(xlsx: Path, session: str, include_uncertain: bool = False) -> pd.DataFrame:
    """
    One row per bottle (Sequence) in the lector's ground-truth sheet, ordered by Sequence.
    excel_t     : seconds since session_start of the push/fill log time ('Time'). Broken times (e.g. 1900-06-02 from an
                  Excel mix-up, times in the wrong order, missing times) are replaced by interpolation on Sequence and
                  flagged in time_imputed.
    bottle_no   : the lector's 'id' = running bottle number in the video (id <= 0: bottle is not in the video)
    gt_tare     : tare in kg read by the lector ('tarra'), fallback = operator value
    gt_tare_pr  : tare in kg typed by the Primagaz operator (Pr_tare_gram / 1000)
    gt_year     : year read by the lector ('year'); values followed by '?' (uncertain) or outside 2000-2100 are ignored
    """
    xl = pd.ExcelFile(xlsx)
    sheet = f"{session}_ground_truth"
    df = pd.read_excel(xlsx, sheet_name=sheet if sheet in xl.sheet_names else xl.sheet_names[0])
    for c in ["Time", "Sequence", "id", "color", "year", "tarra", "Pr_tare_gram", "Primagaz_status"]:
        if c not in df.columns:
            df[c] = np.nan
    if df["Sequence"].isna().all():                           # e.g. 14_55: no Sequence column -> the lector's id is the key
        df["Sequence"] = pd.to_numeric(df["id"], errors="coerce")
    df["Sequence"] = pd.to_numeric(df["Sequence"], errors="coerce")
    # a bottle that IS in the video (has an id) but has no Sequence or a repeated one (e.g. last rows of 13_32, inserted
    # bottles) must not be dropped: give it a unique key above all real Sequence numbers
    idn = pd.to_numeric(df["id"], errors="coerce")
    fix = idn.notna() & (df["Sequence"].isna() | df["Sequence"].duplicated(keep="first"))
    if fix.any():
        base = int(df["Sequence"].max()) if df["Sequence"].notna().any() else 0
        df.loc[fix, "Sequence"] = base + 1000 + idn[fix]
    df = df.dropna(subset=["Sequence"]).copy()                 # rows without Sequence and without id = notes
    df["Sequence"] = df["Sequence"].astype(int)
    df = df.drop_duplicates("Sequence").sort_values("Sequence").reset_index(drop=True)

    start = session_start(session)
    t1 = pd.to_datetime(df["Time"], errors="coerce")
    t1 = t1.where((t1 >= start.normalize()) & (t1 <= start.normalize() + pd.Timedelta(days=1)))   # kills 1900-xx-xx
    secs = (t1 - start).dt.total_seconds().to_numpy(float)
    clean = np.full(len(secs), np.nan)
    last = -np.inf
    for i, v in enumerate(secs):                                # times must grow with the Sequence (max 40 s per bottle)
        if np.isnan(v):
            continue
        if v >= last and (np.isinf(last) or v - last <= 40):
            clean[i] = v
            last = v
    seq = df["Sequence"].to_numpy(float)
    valid = ~np.isnan(clean)
    if valid.sum() >= 2:
        gap = float(np.median(np.diff(clean[valid]) / np.diff(seq[valid])))
        t = np.interp(seq, seq[valid], clean[valid])
        before, after = seq < seq[valid][0], seq > seq[valid][-1]
        t[before] = clean[valid][0] + (seq[before] - seq[valid][0]) * gap
        t[after] = clean[valid][-1] + (seq[after] - seq[valid][-1]) * gap
    else:
        t = secs
    out = pd.DataFrame({"session": session, "Sequence": df["Sequence"], "excel_t": t, "time_imputed": ~valid})
    out["bottle_no"] = pd.to_numeric(df["id"], errors="coerce")
    out["color"] = df["color"].astype(str).str.strip().str.lower()
    out["Primagaz_status"] = df["Primagaz_status"].astype(str).str.strip().str.upper()
    out["classification"] = df["classification"].astype(str).str.strip().str.lower() if "classification" in df else "?"
    out["year_raw"] = df["year"].astype(str).values
    out["tarra_raw"] = df["tarra"].astype(str).values

    tare, tare_unc = zip(*[_num(v) for v in df["tarra"]])
    year, year_unc = zip(*[_num(v) for v in df["year"]])
    out["gt_tare_lector"] = np.where(np.array(tare_unc) & (not include_uncertain), np.nan, tare)
    gy = np.where(np.array(year_unc) & (not include_uncertain), np.nan, year).astype(float)
    out["gt_year"] = np.where((gy >= 2000) & (gy <= 2100), gy, np.nan)          # 1900 = 'no year' in the sheet
    out["gt_tare_pr"] = (pd.to_numeric(df["Pr_tare_gram"], errors="coerce") / 1000.0).values
    out["gt_tare"] = out["gt_tare_lector"].fillna(out["gt_tare_pr"])
    return out


# ----------------------------------------------------------------------------
# tracking helpers
# ----------------------------------------------------------------------------
def box_features(frame, box, band=(0.20, 0.75)) -> dict:
    """Box coords + area + sharpness of the shoulder band + median HSV of the bottle body."""
    import cv2
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    w, h = x2 - x1, y2 - y1
    f = dict(x1=x1, y1=y1, x2=x2, y2=y2, area=int(max(w, 0) * max(h, 0)),
             sharp=0.0, h=np.nan, s=np.nan, v=np.nan)
    if w < 20 or h < 20:
        return f
    sh = frame[y1 + int(h * band[0]): y1 + int(h * band[1]), x1:x2]
    if sh.size:
        sh = cv2.resize(sh, (256, max(8, int(256 * sh.shape[0] / max(sh.shape[1], 1)))), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(sh, cv2.COLOR_BGR2GRAY)
        f["sharp"] = float(cv2.Laplacian(g, cv2.CV_64F).var())
    body = frame[y1 + int(h * 0.30): y1 + int(h * 0.80), x1 + int(w * 0.25): x1 + int(w * 0.75)]
    if body.size:
        hsv = cv2.cvtColor(cv2.resize(body, (32, 32)), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        f["h"], f["s"], f["v"] = [float(x) for x in np.median(hsv, axis=0)]
    return f


def track_events(trk: pd.DataFrame, min_frames: int = 3) -> pd.DataFrame:
    """One row per track: the moment the bottle is closest to the camera (largest box)."""
    rows = []
    for tid, g in trk.groupby("track_id"):
        if len(g) < min_frames:
            continue
        gg = g[g["area"] >= 0.8 * g["area"].max()]
        rows.append(dict(track_id=int(tid), t_event=float(gg["t"].mean()), n_frames=int(len(g)),
                         max_area=int(g["area"].max()),
                         h=float(gg["h"].median()), s=float(gg["s"].median()), v=float(gg["v"].median())))
    if not rows:
        return pd.DataFrame(columns=["track_id", "t_event", "n_frames", "max_area", "h", "s", "v"])
    return pd.DataFrame(rows).sort_values("t_event").reset_index(drop=True)


def classify_colour(h, s, v, cyan_h=(70, 110), min_s=60) -> str:
    """Very simple black/cyan guess from median HSV (OpenCV: H 0-179). Used only as a sanity check."""
    if np.isnan(h):
        return "?"
    return "cyan" if (min_s <= s and cyan_h[0] <= h <= cyan_h[1] and v >= 40) else "black"


# ----------------------------------------------------------------------------
# alignment xlsx rows <-> video tracks  (replaces 'frame = Time - video_start')
# ----------------------------------------------------------------------------
def estimate_lag(excel_t, event_t, lo=-180.0, hi=180.0, step=0.25, tol=2.0) -> float:
    """Constant shift that makes the most xlsx times land on a detected bottle passing."""
    excel_t = np.asarray(excel_t, float)
    event_t = np.asarray(event_t, float)
    best, best_key = 0.0, (-1, 0.0)
    for lag in np.arange(lo, hi + step, step):
        d = np.abs(event_t[None, :] - (excel_t[:, None] + lag)).min(axis=1)
        ok = d <= tol
        key = (int(ok.sum()), -float(d[ok].sum()))
        if key > best_key:
            best_key, best = key, float(lag)
    return best


def match_events(excel_t, event_t, pred_fn, tol=2.0):
    """One-to-one matching (Hungarian) of xlsx rows to events, max distance tol seconds."""
    from scipy.optimize import linear_sum_assignment
    excel_t = np.asarray(excel_t, float)
    event_t = np.asarray(event_t, float)
    if len(excel_t) == 0 or len(event_t) == 0:
        return []
    pred = pred_fn(excel_t)
    cost = np.abs(event_t[None, :] - pred[:, None])
    big = 1e6
    c = np.where(cost <= tol, cost, big)
    r, k = linear_sum_assignment(c)
    return [(int(i), int(j), float(event_t[j] - pred[i])) for i, j in zip(r, k) if c[i, j] < big]


def align(excel_t, event_t, tol=2.0) -> dict:
    """lag search -> match -> robust linear refit (handles clock drift) -> rematch."""
    excel_t = np.asarray(excel_t, float)
    event_t = np.asarray(event_t, float)
    lag = estimate_lag(excel_t, event_t, tol=tol)
    a, b = 1.0, lag
    pairs = match_events(excel_t, event_t, lambda x: x + lag, tol)
    for _ in range(2):
        if len(pairs) < 8:
            break
        xi = excel_t[[p[0] for p in pairs]]
        yi = event_t[[p[1] for p in pairs]]
        for _k in range(2):                                   # drop outliers, refit
            aa, bb = np.polyfit(xi, yi, 1)
            res = yi - (aa * xi + bb)
            keep = np.abs(res) <= max(tol, 3 * 1.4826 * np.median(np.abs(res - np.median(res))))
            if keep.all() or keep.sum() < 8:
                break
            xi, yi = xi[keep], yi[keep]
        aa, bb = np.polyfit(xi, yi, 1)
        if not (0.98 <= aa <= 1.02):                          # implausible drift: only fit the offset
            aa, bb = 1.0, float(np.median(yi - xi))
        a, b = float(aa), float(bb)
        pairs = match_events(excel_t, event_t, lambda x: a * x + b, tol)
    res = np.array([p[2] for p in pairs]) if pairs else np.array([])
    return dict(lag=lag, a=a, b=b, pairs=pairs,
                n_matched=len(pairs), n_excel=len(excel_t), n_events=len(event_t),
                resid_median_abs=float(np.median(np.abs(res))) if len(res) else np.nan,
                resid_p90_abs=float(np.percentile(np.abs(res), 90)) if len(res) else np.nan)


# ----------------------------------------------------------------------------
# OCR : image variants, parsing (regex), voting
# ----------------------------------------------------------------------------
TARE_RANGE = (9.0, 18.0)          # kg, plausible tare of a P10 / P11 / P18 bottle
YEAR_RANGE = (2025, 2045)         # re-certification year (the ground truth goes up to 2039)
STICKER_NET = (10.5, 12.5)        # net weight printed on the hazard sticker: weaker evidence
_TR = str.maketrans({"O": "0", "I": "1", "L": "1", "|": "1", "S": "5", "B": "8", "Q": "0"})
_NUM = r"[0-9OILSBQ|]"
_RE_TARE_KG = re.compile(rf"({_NUM}{{2}})[.,]({_NUM}{{1,2}})K[G6O]")
_RE_BARE = re.compile(rf"({_NUM}{{2}})[.,]({_NUM}{{1,2}})")
_RE_YEAR_KG = re.compile(r"K[G6O][^0-9]{0,3}(20[2-4]\d)(?!\d)")
_RE_YEAR_ANY = re.compile(r"(?<!\d)(20[2-4]\d)(?!\d)")


def _tare_value(g1: str, g2: str):
    try:
        return float(f"{g1.translate(_TR)}.{g2.translate(_TR)}")
    except ValueError:
        return None


_RE_TARE_MIS = re.compile(rf"(?<![0-9])({_NUM}{{2}})[.,]({_NUM})(?:1?6|K)[-~_]")       # '12,516--' / '10,8K-' : KG misread as 16 / 6 / K
_RE_YEAR_TOKEN = re.compile(r"K[GC6O]?[^0-9]{0,3}20[2-4]\d")                                # a 'KG-20xx' box somewhere in the crop


def parse_text(texts, confs=None) -> dict:
    """
    texts : list of strings returned by the OCR engine for ONE image (any order)
    returns {'tare': [(value, weight, kind)], 'year': [(value, weight)]}
    kind = 'kg'   number directly followed by KG (or a KG misread: K6, KC, XG, 16-)
           'pair' stand-alone number + a separate 'KG-20xx' box in the same image (EasyOCR often returns the boxes out of order)
           'bare' stand-alone number token, nothing else supports it
    """
    texts = [str(t) for t in texts]
    if confs is None or len(confs) != len(texts):
        confs = [0.5] * len(texts)
    wconf = 0.5 + 0.5 * (float(np.mean(confs)) if len(confs) else 0.5)
    s = "".join(texts).upper().replace(" ", "")
    s = re.sub(r"XG|KC", "KG", s)
    tares, years = [], []
    kg_vals = set()

    for m in _RE_TARE_KG.finditer(s):
        v = _tare_value(m.group(1), m.group(2))
        if v is not None and TARE_RANGE[0] <= v <= TARE_RANGE[1]:
            # stamped line looks like '12.5KG-2038P15Y': a tare directly followed by a year is the real tare,
            # even when it equals a sticker value (10.5 / 12.5)
            with_year = re.match(r"[^0-9]{0,3}20[2-4]\d", s[m.end():]) is not None
            w = wconf * (1.3 if with_year else (0.5 if v in STICKER_NET else 1.0))
            tares.append((v, w, "kg"))
            kg_vals.add(v)
    for m in _RE_TARE_MIS.finditer(s):
        v = _tare_value(m.group(1), m.group(2))
        if v is not None and v not in kg_vals and TARE_RANGE[0] <= v <= TARE_RANGE[1]:
            tares.append((v, 0.7 * wconf * (0.5 if v in STICKER_NET else 1.0), "kg"))
            kg_vals.add(v)
    boxes = [t.upper().replace(" ", "") for t in texts]
    has_year_box = any(_RE_YEAR_TOKEN.search(b) for b in boxes)
    # a separate 'KG' box: 'KG', 'KG-?', 'KG-20', 'KG-203' (year cut off), 'Kq', 'Ke', 'K6:' ...
    has_kg_box = has_year_box or any(re.fullmatch(r"[^0-9A-Z]*K[GC6OQE]?[^A-Z]*", b) for b in boxes)
    stamp_context = any(re.search(r"P[1I]S[YV]|UN.?[1I]9[6S]5|TAR", b) for b in boxes)   # words printed on the same stamped line
    for t, c in zip(texts, confs):
        tt = re.sub(r"[^0-9A-Z.,|]", "", t.upper())
        m = re.fullmatch(_RE_BARE.pattern, tt)
        if m:
            v = _tare_value(m.group(1), m.group(2))
            if v is not None and v not in kg_vals and TARE_RANGE[0] <= v <= TARE_RANGE[1]:
                if has_kg_box:        # '10.8' in one box, 'KG-2032' / 'KG' in another: same stamped line, boxes out of order
                    tares.append((v, 0.9 * (0.5 + 0.5 * float(c)) * (0.5 if v in STICKER_NET else 1.0), "pair"))
                else:
                    tares.append((v, 0.4 * (0.5 + 0.5 * float(c)), "bare"))

    sy = "|".join(boxes)                      # years are searched with box separators: 'KG-2037' + '10.6' must not become 2037106
    seen = set()
    for m in _RE_YEAR_KG.finditer(sy):
        y = int(m.group(1))
        if YEAR_RANGE[0] <= y <= YEAR_RANGE[1]:
            years.append((y, wconf))
            seen.add(m.start(1))
    for m in _RE_YEAR_ANY.finditer(sy):
        y = int(m.group(1))
        if m.start(1) not in seen and YEAR_RANGE[0] <= y <= YEAR_RANGE[1]:
            years.append((y, (0.8 if stamp_context else 0.6) * wconf))
    return {"tare": tares, "year": years}


# unit tests for the parser: (texts of ONE crop, expected tare, expected year); None = nothing may be accepted from this crop alone.
# Half of them are real EasyOCR strings from our own runs. Every parser change must keep all of them green (WS8 slides: sanity check on the regexps).
PARSER_TESTS = [
 (['T Dar', '1R4', '3', "'10,4", 'KG:', "'2033"], 10.4, 2033), (['02', '15,7 KG', 'ANE', 'PROP', '2'], 15.7, None),
 (['Fport', '6', '10.6', 'KG-2032'], 10.6, 2032), (['KG-2037', 'UN1965 .', 'P1SY-N', '10.8', 'AGaz'], 10.8, 2037),
 (['"5', 'Wng', 'PYIMAGAZ', '0@', '70', '200b]ot', '3a', '1', 'Fobs [', 'Tobs', '49'], None, None), (['PRIMAGAZ', 'UN1965'], None, None),
 (['12,5 KG'], None, None),                                    # sticker value alone: needs a 2nd read of the bottle
 (['IO,8 KG', '2035'], 10.8, 2035), (['10.54KG-2039'], 10.54, 2039),
 (['12.5', 'KG-2038', 'P15Y'], 12.5, 2038), (['UN1965', '10.7 KG-2036', 'P15Y-n U'], 10.7, 2036),
 (['TARE EN KG:', 'VOIR STICK', 'SUR LE POT'], None, None), (['1500', 'LIMITED BY', '13960', '29'], None, None),
 # real strings from our own EasyOCR logs (13_44 / 14_43 runs); expected = what the string says
 (['KG-2032', 'PROP)', '1', 'P1sy-N UNR ', '10.8'], 10.8, 2032),
 (['UN', '(', '}', '1965', 'P1SY', 'KG-2037', '10.6'], 10.6, 2037),
 (['KG-2032', '10.6', 'AGAZ'], 10.6, 2032),
 (['15.9k6-', 'Ngaz'], 15.9, None),
 (['Loj', '615', 'PISY:', '12,516--', 'Rim'], None, None),     # 12.5 with KG misread as '16': sticker value, needs a 2nd read
 (['S0', 'P1SY', 's96lrn', '~IARE', '10.82KG ', '2039', 'UN1965 .', '6'], 10.82, 2039),
 (['8* .', 'Un1965', 'KG-2037 -', '10.5', '64z'], None, 2037), # 10.5 = sticker value -> needs a 2nd read
 (['10 .3', 'UNi965', 'KG?', 'Pisy', '<'], 10.3, None),
 (['Taara', '10.6', '2', "KG-2007 '", 'P1sy-Tr', 'UN1965'], 10.6, None),   # 2007 = manufacturing year, not requalification
 (['UN1965', 'P1SY', '2033'], None, 2033),
 (['10,8KG-2033'], 10.8, 2033), (['10 ,8', 'KG', '-2033'], 10.8, 2033), (['1O.8', 'K6-2O33'], 10.8, None),
 (['UN1965', 'PRIMAGAZ', '1235 kg', '3027'], None, None),      # sticker gross weight, impossible year
 # real strings from the WS6 rerun (14_55): the year is cut off or KG is misread, the tare is in its own box
 (['KG-?', '10.7'], 10.7, None), (['4', 'KG-20', '10.6'], 10.6, None), (['KG-203', '10.8'], 10.8, None),
 (['10.8', 'Kq'], 10.8, None), (['Ke', '2', '10.8'], 10.8, None),
 (['UI', 'Igag', '2039', 'P1SY'], None, 2039),
 (['PRIMAGAZ', 'Iarra I0', 'KG', '0', '2007/0 *', 'VIOSE'], None, None),   # 2007/05 = manufacturing date
 (['20', 'Ahsobar', 'Iro7', '2022', 'Unta6s', 'PRIMABA', '28', '34'], None, None),   # 2022 is outside 2025-2045
]


def run_parser_tests(min_score=0.5, tol=0.05, verbose=True):
    fails = []
    for texts, et, ey in PARSER_TESTS:
        d = parse_text(texts)
        tv, ts, _ = vote_tare(d["tare"]); yv, ys, _ = vote_year(d["year"])
        tv = tv if (tv is not None and ts >= min_score) else None
        yv = yv if (yv is not None and ys >= min_score) else None
        ok_t = (tv is None and et is None) or (tv is not None and et is not None and abs(tv - et) <= tol)
        if not (ok_t and yv == ey):
            fails.append(dict(texts=texts, expected=(et, ey), got=(tv, yv)))
    if verbose:
        print(f"parser unit tests passed: {len(PARSER_TESTS) - len(fails)}/{len(PARSER_TESTS)}")
        for f in fails:
            print("  FAIL", f)
    return dict(passed=len(PARSER_TESTS) - len(fails), total=len(PARSER_TESTS), failures=fails)


def vote_tare(cands, tol=0.06):
    """cands [(value, weight, kind)] -> (value, score, share). Values within tol are one cluster."""
    if not cands:
        return None, 0.0, 0.0
    cands = sorted(cands, key=lambda c: c[0])
    clusters, cur = [], [cands[0]]
    for c in cands[1:]:
        if c[0] - cur[-1][0] <= tol:
            cur.append(c)
        else:
            clusters.append(cur)
            cur = [c]
    clusters.append(cur)
    scored = [(sum(x[1] for x in cl), cl) for cl in clusters]
    best_score, best = max(scored, key=lambda t: t[0])
    d: dict = {}
    for v, w, _ in best:
        d[v] = d.get(v, 0.0) + w
    val = max(d.items(), key=lambda kv: kv[1])[0]
    total = sum(s for s, _ in scored)
    return val, float(best_score), float(best_score / total)


def vote_year(cands):
    """cands [(year, weight)] -> (year, score, share)"""
    if not cands:
        return None, 0.0, 0.0
    d: dict = {}
    for y, w in cands:
        d[y] = d.get(y, 0.0) + w
    y, s = max(d.items(), key=lambda kv: kv[1])
    return int(y), float(s), float(s / sum(d.values()))


def make_variants(img_bgr, names=("clahe", "inv"), long_side=1600) -> dict:
    """Image variants for OCR. NO shrinking below long_side: small print needs pixels."""
    import cv2
    h, w = img_bgr.shape[:2]
    s = long_side / max(h, w)
    base = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    out = {}
    if "raw" in names:
        out["raw"] = base
    if "clahe" in names or "inv" in names or "inv_sharp" in names:
        g = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
        c = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
        if "clahe" in names:
            out["clahe"] = c
        if "inv" in names:
            out["inv"] = 255 - c
        if "inv_sharp" in names:                     # inverted + unsharp mask (sharper digit edges)
            blur = cv2.GaussianBlur(255 - c, (0, 0), 2)
            out["inv_sharp"] = cv2.addWeighted(255 - c, 1.8, blur, -0.8, 0)
    return out


def parse_rows(ocr_df: pd.DataFrame) -> pd.DataFrame:
    """Add parsed candidate lists to a table with columns raw / confs (json strings)."""
    t, y = [], []
    for raw, confs in zip(ocr_df["raw"], ocr_df["confs"]):
        d = parse_text(json.loads(raw), json.loads(confs))
        t.append(d["tare"])
        y.append(d["year"])
    out = ocr_df.copy()
    out["tare_c"] = t
    out["year_c"] = y
    return out


def bottle_table(parsed: pd.DataFrame, gt: pd.DataFrame, variants=None,
                 min_tare_score=0.5, min_year_score=0.5) -> pd.DataFrame:
    """Vote over ALL crops of a bottle (all cameras, all variants) and join to the ground truth."""
    p = parsed if variants is None else parsed[parsed["variant"].isin(list(variants))]
    rows = []
    for seq, g in p.groupby("Sequence"):
        tc = [c for lst in g["tare_c"] for c in lst]
        yc = [c for lst in g["year_c"] for c in lst]
        tv, ts, tsh = vote_tare(tc)
        yv, ys, ysh = vote_year(yc)
        # how many different crops read the winning tare
        agree = g[g["tare_c"].map(lambda lst: tv is not None and any(abs(c[0] - tv) <= 0.06 for c in lst))]
        n_agree = int(agree[["cam", "frame_idx"]].drop_duplicates().shape[0])
        rows.append(dict(Sequence=int(seq), n_crops=int(g[["cam", "frame_idx"]].drop_duplicates().shape[0]),
                         tare=tv if (tv is not None and ts >= min_tare_score) else np.nan,
                         tare_score=ts, tare_share=tsh, tare_n_agree=n_agree,
                         year=yv if (yv is not None and ys >= min_year_score) else np.nan,
                         year_score=ys, year_share=ysh))
    bt = pd.DataFrame(rows, columns=["Sequence", "n_crops", "tare", "tare_score", "tare_share", "tare_n_agree",
                                     "year", "year_score", "year_share"])
    return gt.merge(bt, on="Sequence", how="left")

# ----------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------
def evaluate_bottles(df: pd.DataFrame, tol_fine=0.15, tol_coarse=0.5, truth="gt_tare") -> dict:
    """
    df: one row per bottle with gt_tare, gt_year (truth) and tare, year (AI, NaN = not read).
    Rates are over bottles that HAVE a ground-truth value, so unread bottles count as misses.
    """
    out = {}
    g = df[df[truth].notna()]
    r = g[g["tare"].notna()]
    err = (r["tare"] - r[truth]).astype(float)
    out["tare_n_gt"] = int(len(g))
    out["tare_n_read"] = int(len(r))
    out["tare_read_rate"] = round(len(r) / len(g), 3) if len(g) else None
    out[f"tare_correct_within_{tol_fine}kg_of_all"] = round(int((err.abs() <= tol_fine).sum()) / len(g), 3) if len(g) else None
    out[f"tare_correct_within_{tol_coarse}kg_of_all"] = round(int((err.abs() <= tol_coarse).sum()) / len(g), 3) if len(g) else None
    out[f"tare_correct_within_{tol_fine}kg_of_read"] = round(float((err.abs() <= tol_fine).mean()), 3) if len(r) else None
    out["tare_rmse_g_on_read"] = round(float(np.sqrt((err ** 2).mean()) * 1000), 0) if len(r) else None
    out["tare_mae_g_on_read"] = round(float(err.abs().mean() * 1000), 0) if len(r) else None
    out["tare_bias_g_on_read"] = round(float(err.mean() * 1000), 0) if len(r) else None
    gy = df[df["gt_year"].notna()]
    ry = gy[gy["year"].notna()]
    out["year_n_gt"] = int(len(gy))
    out["year_n_read"] = int(len(ry))
    out["year_read_rate"] = round(len(ry) / len(gy), 3) if len(gy) else None
    out["year_exact_of_all"] = round(int((ry["year"] == ry["gt_year"]).sum()) / len(gy), 3) if len(gy) else None
    out["year_exact_of_read"] = round(float((ry["year"] == ry["gt_year"]).mean()), 3) if len(ry) else None
    if len(ry):
        out["year_within_1_of_read"] = round(float(((ry["year"] - ry["gt_year"]).abs() <= 1).mean()), 3)
    return out


def jsonable(o):
    """json.dump default= for numpy / pandas values"""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ----------------------------------------------------------------------------
# bottle identification WITHOUT the xlsx clock  (WS5 idea: count bottles in order, check with the colours)
#   1. link_chains   : link detections frame-to-frame by position (tracker IDs switch 3-4x per bottle)
#   2. chain_events  : one 'passing' event per moving chain (time it crosses the middle of the image)
#   3. fuse          : estimate the delay between cameras (cyan bottles are the anchor), merge into 1 list
#   4. dp_assign     : give every fused bottle the lector's id (order + black/cyan sequence + spacing)
#   5. heldout_colour_check : proof it works: hide 30% of the xlsx colours, predict them
# ----------------------------------------------------------------------------
CAM_DIRECTION = {"front": +1, "back_left": -1, "back_right": -1}   # +1: bottles move left->right in the image


def is_cyan(h, s):
    """cyan (old green) bottle from the median HSV of the box (OpenCV H 0-179)."""
    return (np.asarray(h) >= 75) & (np.asarray(h) <= 105) & (np.asarray(s) >= 100)


def link_chains(trk: pd.DataFrame, direction: int, max_gap=0.6, v_max=3000, max_dy=250, static_px=40) -> pd.DataFrame:
    """Adds column 'chain' to the per-frame detections. Constant-velocity nearest-neighbour linking."""
    t = trk.copy()
    t["cx"] = (t.x1 + t.x2) / 2
    t["cy"] = (t.y1 + t.y2) / 2
    t = t.sort_values(["t", "cx"]).reset_index(drop=True)
    chains, active = [], []
    cx_all, cy_all, t_all = t.cx.values, t.cy.values, t.t.values
    for tt, idx in t.groupby("t", sort=True).indices.items():
        active = [c for c in active if tt - c["t"] <= max_gap]
        cand = []
        for ci, c in enumerate(active):
            dt = tt - c["t"]
            for ri in idx:
                if abs(cy_all[ri] - c["cy"]) > max_dy:
                    continue
                dx = (cx_all[ri] - c["cx"]) * direction
                if c["n"] == 1:
                    ok = -static_px <= dx <= v_max * dt
                    err = abs(dx)
                else:
                    pred = c["v"] * dt
                    ok = (0 <= dx <= v_max * dt) and abs(dx - pred) <= max(250, 0.6 * abs(pred))
                    err = abs(dx - pred)
                if ok:
                    cand.append((err, ci, ri))
        cand.sort()
        used_c, used_r = set(), set()
        for err, ci, ri in cand:
            if ci in used_c or ri in used_r:
                continue
            c = active[ci]
            dt = t_all[ri] - c["t"]
            vnew = (cx_all[ri] - c["cx"]) * direction / dt
            c["v"] = vnew if c["n"] == 1 else 0.6 * c["v"] + 0.4 * vnew
            c["t"], c["cx"], c["cy"] = t_all[ri], cx_all[ri], cy_all[ri]
            c["idx"].append(ri)
            c["n"] += 1
            used_c.add(ci)
            used_r.add(ri)
        for ri in idx:
            if ri not in used_r:
                c = dict(idx=[ri], t=t_all[ri], cx=cx_all[ri], cy=cy_all[ri], v=0.0, n=1)
                active.append(c)
                chains.append(c)
    chain = np.full(len(t), -1)
    for k, c in enumerate(chains):
        chain[c["idx"]] = k
    t["chain"] = chain
    return t


def chain_events(t: pd.DataFrame, direction: int, W=None, line_frac=0.5, min_span=300, min_n=3, merge_s=1.0) -> pd.DataFrame:
    """One event per moving chain = time it crosses the vertical line at line_frac*W. Chains < min_span px are static."""
    W = W or int(t.x2.max())
    L = W * line_frac
    rows = []
    for k, g in t.groupby("chain"):
        if len(g) < min_n:
            continue
        g = g.sort_values("t")
        span = g.cx.max() - g.cx.min()
        if span < min_span:
            continue
        v = np.polyfit(g.t, g.cx, 1)[0]
        if v * direction < 100:
            continue
        near = g.iloc[np.argsort(np.abs(g.cx.values - L))[:4]]
        if near.t.nunique() >= 2:
            a, b = np.polyfit(near.t, near.cx, 1)
            tc = (L - b) / a if a != 0 else near.t.mean()
        else:
            tc = g.t.iloc[0] + (L - g.cx.iloc[0]) / v
        if not (g.t.min() - 1.0 <= tc <= g.t.max() + 1.0):
            continue
        big = g[g.area >= 0.7 * g.area.max()]
        rows.append(dict(t=float(tc), chains=str(int(k)), span=float(span), speed=float(v),
                         h=float(big.h.median()), s=float(big.s.median()), v=float(big.v.median())))
    if not rows:
        return pd.DataFrame(columns=["t", "chains", "span", "speed", "h", "s", "v", "n_merged"])
    e = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    grp = (e.t.diff() > merge_s).cumsum()
    e = e.groupby(grp).agg(t=("t", "mean"), chains=("chains", ",".join), span=("span", "max"), speed=("speed", "median"),
                           h=("h", "median"), s=("s", "median"), v=("v", "median"), n_merged=("t", "size")).reset_index(drop=True)
    return e


def _offset_score(a, b, lag, tol):
    if len(a) == 0 or len(b) == 0:
        return 0
    return int((np.abs(np.asarray(b)[None, :] - (np.asarray(a)[:, None] + lag)).min(1) <= tol).sum())


def camera_offset(ev_cam: pd.DataFrame, ev_ref: pd.DataFrame, lo=-15, hi=15, step=0.05) -> dict:
    """Delay to add to this camera's times to get the reference camera's time. Cyan bottles are irregular, so they
    give one sharp peak (all bottles alone are ~periodic and give several peaks)."""
    ca, cr = ev_cam[is_cyan(ev_cam.h, ev_cam.s)].t.values, ev_ref[is_cyan(ev_ref.h, ev_ref.s)].t.values
    lags = np.arange(lo, hi + step, step)
    sc = np.array([3 * _offset_score(ca, cr, l, 0.7) + 0.2 * _offset_score(ev_cam.t.values, ev_ref.t.values, l, 0.5) for l in lags])
    i = int(np.argmax(sc))
    return dict(offset_s=round(float(lags[i]), 2), peak=round(float(sc[i]), 1), median=round(float(np.median(sc)), 1),
                cyan_pairs=_offset_score(ca, cr, lags[i], 0.7))


def fuse(E: dict, ref="front", tol=0.9):
    """E {cam: chain_events} -> (offsets, fused bottles in time order with the member chains per camera)."""
    off = {ref: dict(offset_s=0.0)}
    for c in E:
        if c != ref:
            off[c] = camera_offset(E[c], E[ref])
    rows = []
    for c, e in E.items():
        for r in e.itertuples():
            rows.append(dict(cam=c, t=r.t + off[c]["offset_s"], t_cam=r.t, cyan=bool(is_cyan(r.h, r.s)), chains=r.chains))
    a = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    bott, cur = [], None
    for r in a.itertuples():
        if cur is not None and r.t - cur["t0"] <= tol and r.cam not in cur["m"]:
            cur["m"][r.cam] = r
        else:
            cur = dict(t0=r.t, m={r.cam: r})
            bott.append(cur)
    out = []
    for b in bott:
        m = b["m"]
        votes = [x.cyan for x in m.values()]
        row = dict(t=float(np.mean([x.t for x in m.values()])), n_cams=len(m), cams=",".join(sorted(m)),
                   cyan_votes=int(sum(votes)), cyan=bool(sum(votes) * 2 > len(votes) or (len(votes) == 2 and sum(votes) >= 1)))
        for c in E:
            row[f"chains_{c}"] = m[c].chains if c in m else ""
            row[f"t_{c}"] = float(m[c].t_cam) if c in m else np.nan
        out.append(row)
    return off, pd.DataFrame(out)


def dp_assign(f: pd.DataFrame, gt_colour, spacing=None, w_col=2.0, w_skip_ev=1.5, w_time=1.0, window=6):
    """Monotone alignment of the fused bottles (time order) to the lector's bottle list (id order).
    gt_colour: 'C' cyan / 'b' black / '?' per id.  Returns (index into gt for every fused bottle or -1, spacing)."""
    n, m = len(f), len(gt_colour)
    t = f.t.values
    cy = f.cyan.values.astype(bool)
    spacing = spacing or float(np.median(np.diff(t)))
    gC = np.array([g == "C" for g in gt_colour])
    gQ = np.array([g == "?" for g in gt_colour])
    col = np.where(gQ[None, :], 0.3, np.where(gC[None, :] == cy[:, None], 0.0, np.where(gC[None, :], 1.5 * w_col, w_col)))
    INF = 1e18
    D = np.full((n, m), INF)
    P = np.full((n, m, 2), -1, int)
    for j in range(n):
        for i in range(m):
            best, arg = w_skip_ev * j + col[j, i], (-1, -1)
            for jp in range(max(0, j - window), j):
                dt = t[j] - t[jp]
                skip = w_skip_ev * (j - jp - 1)
                for ip in range(max(0, i - window), i):
                    if D[jp, ip] >= INF:
                        continue
                    k = i - ip
                    c = D[jp, ip] + skip + w_time * min(abs(dt / spacing - k), 3.0) + 0.6 * (k - 1) + col[j, i]
                    if c < best:
                        best, arg = c, (jp, ip)
            D[j, i] = best
            P[j, i] = arg
    endc = D + w_skip_ev * (n - 1 - np.arange(n))[:, None]
    j, i = np.unravel_index(np.argmin(endc), endc.shape)
    assign = np.full(n, -1)
    while j >= 0:
        assign[j] = i
        j, i = P[j, i]
    return assign, spacing


def colour_code(c) -> str:
    c = str(c).strip().lower()
    return "C" if c.startswith("cyan") else ("b" if c == "black" else "?")


def heldout_colour_check(f: pd.DataFrame, gt_colour, reps=5, hide_share=0.3, seed=0) -> dict:
    """Hide 30% of the xlsx colours, assign ids, check the hidden ones. Same with shuffled colours = chance level."""
    rng = np.random.default_rng(seed)
    gt_colour = np.asarray(gt_colour)
    out = {}
    for name, shuffle in [("real", False), ("shuffled_colours_baseline", True)]:
        ok = tot = cy_ok = cy_tot = 0
        for _ in range(reps):
            g = rng.permutation(gt_colour) if shuffle else gt_colour.copy()
            hide = rng.random(len(g)) < hide_share
            gin = g.copy()
            gin[hide] = "?"
            a, _ = dp_assign(f, gin)
            for j, i in enumerate(a):
                if i >= 0 and hide[i] and g[i] != "?":
                    tot += 1
                    ok += int((g[i] == "C") == bool(f.cyan.values[j]))
                    if g[i] == "C":
                        cy_tot += 1
                        cy_ok += int(bool(f.cyan.values[j]))
        out[name] = dict(hidden_colour_accuracy=round(ok / max(tot, 1), 3), hidden_cyan_recall=round(cy_ok / max(cy_tot, 1), 3))
    return out


def identify_bottles(tracks: dict, gt: pd.DataFrame, ref="front", min_span=300, check_reps=5):
    """tracks {cam: per-frame detections csv}, gt from load_gt (needs bottle_no + color).
    Returns (fused bottles with 'bottle_no', per-camera detections with 'chain', report dict)."""
    linked = {c: link_chains(tr, CAM_DIRECTION[c]) for c, tr in tracks.items()}
    E = {c: chain_events(linked[c], CAM_DIRECTION[c], min_span=min_span) for c in linked}
    off, f = fuse(E, ref)
    vid = gt[gt.bottle_no >= 1].sort_values("bottle_no").reset_index(drop=True)
    gc = np.array([colour_code(c) for c in vid.color])
    a, spacing = dp_assign(f, gc)
    f["bottle_no"] = np.where(a >= 0, vid.bottle_no.values[np.clip(a, 0, None)], -1).astype(int)
    m = f.bottle_no >= 1
    gcm = gc[a[m.values]]
    cym = f.cyan.values[m.values]
    rep = dict(
        events_per_camera={c: int(len(e)) for c, e in E.items()},
        camera_offsets_to_front=off,
        fused_bottles=int(len(f)), bottles_in_xlsx_video=int(len(vid)),
        fused_seen_by_cameras={int(k): int(v) for k, v in f.n_cams.value_counts().sort_index().items()},
        spacing_s=round(spacing, 2),
        ids_assigned=int(m.sum()), id_coverage=round(float(m.sum()) / len(vid), 3), extra_events=int((~m).sum()),
        colour_agreement_on_assigned=round(float(((gcm == "C") == cym)[gcm != "?"].mean()), 3),
        cyan_in_xlsx=int((gc == "C").sum()), cyan_matched_to_cyan=int(((gcm == "C") & cym).sum()),
        heldout_check=heldout_colour_check(f, gc, reps=check_reps) if check_reps else None)
    return f, linked, rep


# ----------------------------------------------------------------------------
# WS8: push / fill decision + the three ranking metrics
# ----------------------------------------------------------------------------
def to_kg(col) -> pd.Series:
    """'10.7?' -> 10.7, '?' / empty -> NaN, '10,8' -> 10.8"""
    s = pd.Series(col).astype(str).str.replace(",", ".").str.replace("?", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def decide(ai_class, ai_tare, ai_year, year_rule="only_read_expired",
           tare_score=None, tare_share=None, min_tare_score=0.0, min_tare_share=0.0,
           n_agree=None, min_agree=1):
    """One bottle -> 'push' / 'fill'."""
    if ai_class == "nok":
        return "push"
    if ai_tare is None or pd.isna(ai_tare):
        return "push"
    if n_agree is not None and not pd.isna(n_agree) and n_agree < min_agree:
        return "push"                                  # one crop alone is not enough
    if tare_score is not None and not pd.isna(tare_score) and tare_score < min_tare_score:
        return "push"
    if tare_share is not None and not pd.isna(tare_share) and tare_share < min_tare_share:
        return "push"
    if ai_year is not None and not pd.isna(ai_year) and ai_year < 2025:
        return "push"
    if year_rule in ("unknown_is_push", "must_read") and (ai_year is None or pd.isna(ai_year)):
        return "push"
    return "fill"

def ws8_metrics(df: pd.DataFrame) -> dict:
    """df in the lector's format: tarra, PR_tarra, AI_tarra, AI_push_or_fill, PR_push_or_fill.
    The 3 WS8 benchmark metrics: dangerous_overfills, F3, net_gas_rmsdev_g_on_filled (+ tare_rmse_g on every bottle with a
    tare read, which is the 'RMSE tare' used in our WS8 report). Always report n next to them."""
    n = len(df)
    lector = to_kg(df["tarra"])
    ref = lector.fillna(to_kg(df["PR_tarra"]))
    ai_tare = to_kg(df["AI_tarra"])
    ai_push = df["AI_push_or_fill"].astype(str).str.strip().str.lower().eq("push").values
    pr_push = df["PR_push_or_fill"].astype(str).str.strip().str.lower().eq("push").values
    overfill = (ai_tare - lector).values
    dangerous = (~ai_push) & (overfill > 0.5)

    def f3(push):
        tp = int((push & pr_push).sum())
        r = tp / pr_push.sum() if pr_push.sum() else np.nan
        p = tp / push.sum() if push.sum() else np.nan
        return (10 * p * r / (9 * p + r)) if tp else 0.0, tp, r, p

    F3, tp, rec, prec = f3(ai_push)
    read = (ai_tare.notna() & ref.notna()).values
    err = (ai_tare[read] - ref[read]).values * 1000
    base = f3(np.ones(n, bool))[0]
    # WS8 metric 3 = RMS deviation of the FILLED net gas weight. A bottle is filled to AI tare + 15 kg, so the net gas
    # it really gets is 15 kg + (AI tare - real tare): the deviation equals the tare error, counted on FILLED bottles only.
    filled = (~ai_push) & ai_tare.notna().values & ref.notna().values
    dev = (ai_tare[filled] - ref[filled]).values * 1000
    return dict(bottles=n,
                net_gas_rmsdev_g_on_filled=round(float(np.sqrt((dev ** 2).mean())), 0) if filled.any() else None,
                filled_bottles_with_reference=int(filled.sum()),
                dangerous_overfills=int(dangerous.sum()), dangerous_overfill_pct=round(100 * dangerous.mean(), 2),
                filled_without_tare=int(((~ai_push) & ai_tare.isna().values).sum()),
                operator_pushes=int(pr_push.sum()), ai_pushes=int(ai_push.sum()), ai_fills=int((~ai_push).sum()),
                push_recall=round(rec, 3), push_precision=round(prec, 3), F3=round(F3, 3),
                F3_always_push_baseline=round(base, 3), F3_gain_over_baseline=round(F3 - base, 3),
                tare_reads=int(read.sum()), tare_rmse_g=round(float(np.sqrt((err ** 2).mean())), 0) if read.any() else None,
                tare_bias_g=round(float(err.mean()), 0) if read.any() else None,
                tare_reads_within_500g=int((np.abs(err) <= 500).sum()),
                # strict-policy checks: no operator push and no NOK bottle may be filled
                missed_pushes=int(((~ai_push) & pr_push).sum()),
                nok_filled=int(((~ai_push) & df["classification"].astype(str).str.lower().eq("nok").values).sum()) if "classification" in df else None,
                correct_fills=int(((~ai_push) & (~pr_push) & ~dangerous).sum()),
                filled_with_tare_and_year=int(((~ai_push) & ai_tare.notna().values & pd.to_numeric(df.get("AI_year"), errors="coerce").notna().values).sum()) if "AI_year" in df else None)


# ----------------------------------------------------------------------------
# pipeline per session (used by WS6 for 14_43 / 14_55 and by WS8 for 13_44 / 13_32)
# ----------------------------------------------------------------------------
import cv2
CAMS = ["front", "back_left", "back_right"]


def auroc(y, score) -> float | None:
    """Area under the ROC curve (rank formula, ties averaged). None if only one class is present."""
    y = np.asarray(y, bool)
    s = pd.Series(np.asarray(score, float)).rank().to_numpy()
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    return float((s[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def track_video(video: Path, out_csv: Path, model_path: Path, stride=3, conf=0.25, imgsz=960, band=(0.20, 0.75)) -> pd.DataFrame:
    """YOLO + ByteTrack on every `stride`-th frame. Cached in out_csv."""
    if Path(out_csv).exists():
        return pd.read_csv(out_csv)
    from ultralytics import YOLO
    from tqdm.auto import tqdm
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, idx = [], 0
    pbar = tqdm(total=n // stride + 1, desc=Path(video).name)
    while cap.grab():
        if idx % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                r = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, imgsz=imgsz, verbose=False)[0]
                if r.boxes is not None and r.boxes.id is not None:
                    for b, i, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        rows.append({**box_features(frame, b, band), "frame_idx": idx, "t": idx / fps, "track_id": int(i), "conf": float(c)})
            pbar.update(1)
        idx += 1
    cap.release()
    pbar.close()
    df = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def bottle_ids_session(session: str, root: Path, out_dir: Path, track_dir: Path, model_path: Path,
                       stride=3, conf=0.25, imgsz=960, min_span=300, check_reps=5):
    """Detect + track every camera, link, merge and give every bottle the lector's id.
    Writes <track_dir>/<s>_<cam>_tracks.csv, _chains.csv and <out_dir>/bottles_<s>.csv, bottle_map_<s>.csv, bottle_gt_<s>.csv.
    Returns (gt, fused bottles, report)."""
    out_dir, track_dir = Path(out_dir), Path(track_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xlsx = find_session_file(session, "gt", root)
    assert xlsx is not None, f"no ground-truth xlsx for {session}"
    tracks = {}
    for cam in CAMS:
        video = find_session_file(session, "video", root, cam)
        csv = track_dir / f"{session}_{cam}_tracks.csv"
        assert video is not None or csv.exists(), f"no video for {session}/{cam}"
        tracks[cam] = track_video(video, csv, model_path, stride, conf, imgsz)
    gt = load_gt(xlsx, session)
    f, linked, rep = identify_bottles(tracks, gt, min_span=min_span, check_reps=check_reps)
    for c in CAMS:
        linked[c].to_csv(track_dir / f"{session}_{c}_chains.csv", index=False)
    seq_of = gt.dropna(subset=["bottle_no"]).set_index("bottle_no")["Sequence"].to_dict()
    f["Sequence"] = f.bottle_no.map(seq_of)
    f.to_csv(out_dir / f"bottles_{session}.csv", index=False)
    rows = []
    for r in f[f.bottle_no >= 1].itertuples():
        for c in CAMS:
            ch = getattr(r, f"chains_{c}")
            if isinstance(ch, str) and ch:
                rows.append(dict(session=session, Sequence=int(r.Sequence), bottle_no=int(r.bottle_no), cam=c, chains=ch, cyan_pred=bool(r.cyan)))
    pd.DataFrame(rows).to_csv(out_dir / f"bottle_map_{session}.csv", index=False)
    fb = f[f.bottle_no >= 1].set_index("bottle_no")
    gt["in_video"] = gt.bottle_no >= 1
    gt["identified"] = gt.bottle_no.isin(fb.index)
    gt["n_cams"] = gt.bottle_no.map(fb.n_cams).fillna(0).astype(int)
    gt["col_pred"] = gt.bottle_no.map(fb.cyan.map({True: "cyan", False: "black"}))
    gt.to_csv(out_dir / f"bottle_gt_{session}.csv", index=False)
    return gt, f, rep


def _pick_crops(g: pd.DataFrame, k: int, gap: int, W: int):
    g = g.copy()
    cut = (g["x1"] <= 3) | (g["x2"] >= W - 3) | (g["y1"] <= 3)           # box touches the image edge
    g["q"] = (g["area"] / g["area"].max()) * (g["sharp"] / max(g["sharp"].max(), 1e-6)) * np.where(cut, 0.3, 1.0)
    chosen = []
    for r in g.sort_values("q", ascending=False).itertuples():
        if all(abs(r.frame_idx - c.frame_idx) >= gap for c in chosen):
            chosen.append(r)
        if len(chosen) == k:
            break
    return chosen


def rel(root: Path, p) -> Path:
    """Project-relative path written on Windows or Linux -> absolute path."""
    return Path(root) / str(p).replace("\\", "/")


def cut_ocr_crops(session: str, root: Path, bottle_map_csv: Path, track_dir: Path, crop_dir: Path, manifest_csv: Path,
                  k_per_cam=3, min_gap=12, band_black=(0.35, 0.75), band_cyan=(0.05, 0.75), margin=0.03) -> pd.DataFrame:
    """Up to k crops of the stamped line per bottle and camera, cut from the video. Crops already listed in
    manifest_csv (and on disk) are re-used. Returns the manifest rows of this session."""
    root, crop_dir, man_csv = Path(root), Path(crop_dir), Path(manifest_csv)
    crop_dir.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(man_csv) if man_csv.exists() else pd.DataFrame(columns=["session", "crop_path"])
    old = old[old.crop_path.map(lambda p: rel(root, p).exists()).astype(bool)]   # boolean row mask (also when empty)
    if session in set(old.session):
        return old[old.session == session].reset_index(drop=True)
    bm = pd.read_csv(bottle_map_csv)
    rows = []
    for cam in CAMS:
        trk = pd.read_csv(Path(track_dir) / f"{session}_{cam}_chains.csv")
        video = find_session_file(session, "video", root, cam)
        cap = cv2.VideoCapture(str(video))
        FW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        want = []
        for r in bm[bm.cam == cam].itertuples():
            g = trk[trk.chain.isin([int(x) for x in str(r.chains).split(",")])]
            if len(g) == 0:
                continue
            band = band_cyan if r.cyan_pred else band_black
            for c in _pick_crops(g, k_per_cam, min_gap, FW):
                want.append(dict(session=session, Sequence=int(r.Sequence), bottle_no=int(r.bottle_no), cam=cam,
                                 band_lo=band[0], band_hi=band[1], frame_idx=int(c.frame_idx),
                                 x1=int(c.x1), y1=int(c.y1), x2=int(c.x2), y2=int(c.y2)))
        need = {}
        for w in want:
            need.setdefault(w["frame_idx"], []).append(w)
        i, last = 0, (max(need) if need else -1)
        while i <= last and cap.grab():
            if i in need:
                ok, frame = cap.retrieve()
                if ok:
                    H, W = frame.shape[:2]
                    for w in need[i]:
                        h, bw = w["y2"] - w["y1"], w["x2"] - w["x1"]
                        ya, yb = int(w["y1"] + h * (w["band_lo"] - margin)), int(w["y1"] + h * (w["band_hi"] + margin))
                        xa, xb = int(w["x1"] - bw * margin), int(w["x2"] + bw * margin)
                        crop = frame[max(0, ya):min(H, yb), max(0, xa):min(W, xb)]
                        if crop.size == 0:
                            continue
                        p = crop_dir / f"{session}_{w['Sequence']:06d}_{cam}_{i:07d}.jpg"
                        cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        rows.append({**w, "crop_path": p.relative_to(root).as_posix()})
            i += 1
        cap.release()
        print(f"{session}/{cam}: {sum(1 for r in rows if r['cam'] == cam)} crops")
    new = pd.DataFrame(rows)
    man_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([old, new], ignore_index=True).to_csv(man_csv, index=False)
    return new


def ocr_crops(manifest: pd.DataFrame, root: Path, ocr_csv: Path, variants=("inv",), long_side=1200,
              cam_order=("back_left", "back_right", "front"), save_every=10, rotation_info=None) -> pd.DataFrame:
    """EasyOCR on every crop and variant. Resumable: rows already in ocr_csv are skipped.
    rotation_info, e.g. [90, 180, 270], also reads text that is turned (top camera)."""
    import easyocr, torch, gc
    from tqdm.auto import tqdm
    ocr_csv = Path(ocr_csv)
    done_rows = pd.read_csv(ocr_csv) if ocr_csv.exists() else pd.DataFrame()
    done = set(zip(done_rows.crop_path, done_rows.variant)) if len(done_rows) else set()
    rows = done_rows.to_dict("records") if len(done_rows) else []
    todo = manifest[np.array([not all((p, v) in done for v in variants) for p in manifest.crop_path], dtype=bool)]
    if len(todo):
        reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
        todo = todo.assign(_o=todo.cam.map({c: i for i, c in enumerate(cam_order)})).sort_values(["_o", "session", "Sequence"])
        for n, r in enumerate(tqdm(list(todo.itertuples()), desc="OCR"), 1):
            img = cv2.imread(str(rel(root, r.crop_path)))
            if img is None:
                continue
            for v, vimg in make_variants(img, variants, long_side).items():
                if (r.crop_path, v) in done:
                    continue
                res = reader.readtext(vimg, detail=1, paragraph=False, rotation_info=rotation_info)
                rows.append(dict(session=r.session, Sequence=int(r.Sequence), cam=r.cam, frame_idx=int(r.frame_idx),
                                 crop_path=r.crop_path, variant=v, raw=json.dumps([t for _, t, _ in res]),
                                 confs=json.dumps([round(float(c), 3) for _, _, c in res])))
            if n % save_every == 0:
                pd.DataFrame(rows).to_csv(ocr_csv, index=False)
                gc.collect()
        pd.DataFrame(rows).to_csv(ocr_csv, index=False)
    out = pd.DataFrame(rows, columns=["session", "Sequence", "cam", "frame_idx", "crop_path", "variant", "raw", "confs"])
    return out[out.crop_path.isin(set(manifest.crop_path)) & out.variant.isin(list(variants))]


def ocr_results(ocr: pd.DataFrame, gt: pd.DataFrame, min_tare_score=0.5, min_year_score=0.5, tol_fine=0.15, tol_coarse=0.5):
    """Parse + vote per bottle, join with the ground truth (bottles in the video) and score. Returns (table, metrics)."""
    gt = gt[gt.in_video] if "in_video" in gt else gt
    tab = bottle_table(parse_rows(ocr), gt, None, min_tare_score, min_year_score)
    m = evaluate_bottles(tab, tol_fine, tol_coarse, truth="gt_tare")
    crops = ocr.drop_duplicates(["Sequence", "cam", "frame_idx"])
    m.update(bottles_in_video=int(len(gt)), bottles_with_crops=int(tab.n_crops.notna().sum()),
             crops=int(len(crops)), crops_per_camera=crops.groupby("cam").size().to_dict())
    return tab, m


def full_bottle_crops(session: str, root: Path, bottle_map_csv: Path, track_dir: Path, crop_dir: Path) -> pd.DataFrame:
    """One crop of the whole bottle per bottle and camera (largest box not cut by the image edge), for the classifier."""
    root, crop_dir = Path(root), Path(crop_dir)
    crop_dir.mkdir(parents=True, exist_ok=True)
    bm = pd.read_csv(bottle_map_csv)
    rows = []
    for cam in CAMS:
        trk = pd.read_csv(Path(track_dir) / f"{session}_{cam}_chains.csv")
        W = int(trk.x2.max())
        need = {}
        for r in bm[bm.cam == cam].itertuples():
            g = trk[trk.chain.isin([int(x) for x in str(r.chains).split(",")])].copy()
            if g.empty:
                continue
            g["q"] = g.area * np.where((g.x1 <= 3) | (g.x2 >= W - 3), 0.3, 1.0)
            b = g.loc[g.q.idxmax()]
            need.setdefault(int(b.frame_idx), []).append(dict(Sequence=int(r.Sequence), x1=int(b.x1), y1=int(b.y1), x2=int(b.x2), y2=int(b.y2)))
        cap = cv2.VideoCapture(str(find_session_file(session, "video", root, cam)))
        i, last = 0, (max(need) if need else -1)
        while i <= last and cap.grab():
            if i in need:
                ok, fr = cap.retrieve()
                for w in need[i] if ok else []:
                    p = crop_dir / f"{session}_{w['Sequence']:06d}_{cam}.jpg"
                    cv2.imwrite(str(p), fr[w["y1"]:w["y2"], w["x1"]:w["x2"]])
                    rows.append(dict(session=session, Sequence=w["Sequence"], cam=cam, crop=p.relative_to(root).as_posix()))
            i += 1
        cap.release()
    return pd.DataFrame(rows)


def classify_crops(crops: pd.DataFrame, root: Path, model_path: Path) -> pd.DataFrame:
    """P(NOK) per crop with the YOLO11n-cls OK/NOK classifier of WS5."""
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    nok = [k for k, v in model.names.items() if str(v).lower() == "nok"][0]
    p = []
    for c in crops.crop:
        r = model.predict(str(rel(root, c)), verbose=False)[0]
        p.append(round(float(r.probs.data[nok]), 4))
    return crops.assign(p_nok=p)


# ----------------------------------------------------------------------------
# demo video: the 3 cameras side by side, every bottle labelled with the lector's id
# ----------------------------------------------------------------------------
def busiest_window(bottles: pd.DataFrame, dur_s=45.0, min_cams=2) -> float:
    """Start time (s) of the window with the most bottles seen by >= min_cams cameras."""
    t = np.sort(bottles.loc[(bottles.bottle_no >= 1) & (bottles.n_cams >= min_cams), "t"].to_numpy())
    if len(t) == 0:
        return 0.0
    counts = [np.sum((t >= s) & (t < s + dur_s)) for s in t]
    return float(max(0.0, t[int(np.argmax(counts))] - 2.0))


def render_bottle_video(session: str, root: Path, bottle_map_csv: Path, track_dir: Path, labels: dict, out_path: Path,
                        start_s=60.0, dur_s=45.0, cam_w=640, hold=3, title="", crf=30):
    """Write an mp4 with front | back_left | back_right side by side. Boxes come from the cached chains;
    labels = {Sequence: (text, (b, g, r))}. Chains that are not linked to a bottle are drawn thin and grey."""
    import shutil, subprocess
    root, out_path = Path(root), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bm = pd.read_csv(bottle_map_csv)
    caps, boxes, fps = {}, {}, 23.0
    for cam in CAMS:
        seq_of = {int(c): int(r.Sequence) for r in bm[bm.cam == cam].itertuples() for c in str(r.chains).split(",")}
        trk = pd.read_csv(Path(track_dir) / f"{session}_{cam}_chains.csv")
        cap = cv2.VideoCapture(str(find_session_file(session, "video", root, cam)))
        fps = cap.get(cv2.CAP_PROP_FPS) or fps
        f0, f1 = int(start_s * fps), int((start_s + dur_s) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        caps[cam] = cap
        t = trk[(trk.frame_idx >= f0 - hold) & (trk.frame_idx <= f1)]
        boxes[cam] = {f: [(int(r.x1), int(r.y1), int(r.x2), int(r.y2), seq_of.get(int(r.chain))) for r in g.itertuples()]
                      for f, g in t.groupby("frame_idx")}
    W0, H0 = int(caps["front"].get(3)), int(caps["front"].get(4))
    s = cam_w / W0
    cam_h = int(round(H0 * s / 2) * 2)
    bar = 36
    size = (cam_w * len(CAMS), cam_h + bar)
    ff = shutil.which("ffmpeg")
    if not ff:
        try:                                                    # pip install imageio-ffmpeg: ffmpeg bundled with Python
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ff = None
    if ff:
        proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)], stdin=subprocess.PIPE)
        write = lambda img: proc.stdin.write(img.tobytes())
    else:                                                       # no ffmpeg: mp4v (plays in VLC, not in a browser)
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        write = vw.write
    font = cv2.FONT_HERSHEY_SIMPLEX
    for f in range(f0, f1):
        tiles = []
        for cam in CAMS:
            ok, frame = caps[cam].read()
            img = cv2.resize(frame, (cam_w, cam_h)) if ok else np.zeros((cam_h, cam_w, 3), np.uint8)
            last = next((g for g in range(f, f - hold, -1) if g in boxes[cam]), None)
            for x1, y1, x2, y2, seq in (boxes[cam].get(last, []) if last is not None else []):
                p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
                if seq is None or seq not in labels:
                    cv2.rectangle(img, p1, p2, (150, 150, 150), 1)
                    continue
                text, col = labels[seq]
                cv2.rectangle(img, p1, p2, col, 2)
                for k, line in enumerate(text.split("\n")):
                    y = max(14, p1[1] - 6) + 15 * k
                    cv2.putText(img, line, (p1[0] + 3, y), font, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, line, (p1[0] + 3, y), font, 0.45, col, 1, cv2.LINE_AA)
            cv2.putText(img, cam, (8, cam_h - 10), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
        top = np.zeros((bar, size[0], 3), np.uint8)
        cv2.putText(top, f"{title}   t = {f / fps:6.1f} s", (10, 25), font, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        write(np.vstack([top, np.hstack(tiles)]))
    for c in caps.values():
        c.release()
    if ff:
        proc.stdin.close(); proc.wait()
    else:
        vw.release()
    return out_path


def _fmt(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def ws6_video_labels(bottle_results: pd.DataFrame) -> dict:
    """WS6 label: lector id, colour, xlsx tare and OCR tare. Green = OCR read the right tare, yellow = linked, no read."""
    out = {}
    for r in bottle_results.itertuples():
        read = not pd.isna(r.tare)
        ok = read and not pd.isna(r.gt_tare) and abs(r.tare - r.gt_tare) <= 0.15
        col = (0, 220, 0) if ok else ((0, 0, 255) if read else (0, 220, 255))
        out[int(r.Sequence)] = (f"id {int(r.Sequence)} {r.color}\nxlsx {_fmt(r.gt_tare)} OCR {_fmt(r.tare)}", col)
    return out


def ws8_video_labels(results: pd.DataFrame) -> dict:
    """WS8 label: lector id, AI decision and operator decision. Green = same as operator, orange = extra push, red = AI fills an operator push."""
    out = {}
    for r in results.itertuples():
        ai, op = r.AI_push_or_fill, r.PR_push_or_fill
        col = (0, 220, 0) if ai == op else ((0, 0, 255) if ai == "fill" else (0, 165, 255))
        tare = f" tare {_fmt(r.AI_tarra)}" if not pd.isna(r.AI_tarra) else ""
        out[int(r.Sequence)] = (f"id {int(r.Sequence)}\nAI {ai}{tare} | op {op}", col)
    return out


# ----------------------------------------------------------------------------
# WS9: top camera (13_44, 13_32)
# ----------------------------------------------------------------------------
CAM_DIRECTION["top"] = +1


def find_bottles_top(video: Path, out_csv: Path, stride=3, scale=0.25, r_min=380, r_max=470, t_range=None) -> pd.DataFrame:
    """Bottles seen from above: the top of the bottle is a circle. Hough circles on a small grey frame, the strongest
    circle with a radius between r_min and r_max (px, full size) per frame. h, s, v are taken inside the circle
    (cyan pixels when at least 15% of the circle is cyan). Same columns as track_video. Cached in out_csv."""
    if Path(out_csv).exists() and t_range is None:
        return pd.read_csv(out_csv)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 23.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0, f1 = (0, n) if t_range is None else (int(t_range[0] * fps), min(n, int(t_range[1] * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    rows, idx = [], f0
    while idx < f1 and cap.grab():
        if idx % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                g = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 5)
                c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=150, param1=100, param2=40,
                                     minRadius=int(r_min * scale), maxRadius=int(r_max * scale))
                if c is not None:
                    x, y, r = (c[0][0] / scale)
                    H, W = frame.shape[:2]
                    box = [max(0, x - r), max(0, y - r), min(W - 1, x + r), min(H - 1, y + r)]
                    feat = box_features(frame, box, (0.0, 1.0))
                    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                    mask = np.zeros(small.shape[:2], np.uint8)
                    cv2.circle(mask, (int(x * scale), int(y * scale)), int(0.95 * r * scale), 255, -1)
                    px = hsv[mask > 0]
                    cy = (px[:, 0] >= 70) & (px[:, 0] <= 100) & (px[:, 1] >= 80)
                    body = px[cy] if cy.mean() >= 0.15 else px
                    feat.update(h=float(np.median(body[:, 0])), s=float(np.median(body[:, 1])),
                                v=float(np.median(body[:, 2])), cyan_frac=float(cy.mean()))
                    rows.append({**feat, "frame_idx": idx, "t": idx / fps, "track_id": 0, "conf": 1.0, "r": float(r)})
        idx += 1
    cap.release()
    df = pd.DataFrame(rows)
    if t_range is None:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def top_bottle_ids(session: str, root: Path, out_dir: Path, track_dir: Path, min_span=300, check_reps=5):
    """Bottle IDs from the top camera alone: link the circles into chains, one event per passing bottle, align the
    order and black/cyan colour with the logfile. Writes <out_dir>/top_bottle_map_<s>.csv and top_bottle_gt_<s>.csv."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    xlsx = find_session_file(session, "gt", root)
    video = find_session_file(session, "video", root, "top")
    tr = find_bottles_top(video, Path(track_dir) / f"{session}_top_circles.csv")
    gt = load_gt(xlsx, session)
    f, linked, rep = identify_bottles({"top": tr}, gt, ref="top", min_span=min_span, check_reps=check_reps)
    linked["top"].to_csv(Path(track_dir) / f"{session}_top_chains.csv", index=False)
    seq_of = gt.dropna(subset=["bottle_no"]).set_index("bottle_no")["Sequence"].to_dict()
    f["Sequence"] = f.bottle_no.map(seq_of)
    m = f[f.bottle_no >= 1]
    bm = pd.DataFrame(dict(session=session, Sequence=m.Sequence.astype(int), bottle_no=m.bottle_no.astype(int), cam="top",
                           chains=m.chains_top, cyan_pred=m.cyan.astype(bool)))
    bm.to_csv(out_dir / f"top_bottle_map_{session}.csv", index=False)
    gt["in_video"] = gt.bottle_no >= 1
    gt["identified"] = gt.bottle_no.isin(m.bottle_no)
    gt["col_pred"] = gt.bottle_no.map(m.set_index("bottle_no").cyan.map({True: "cyan", False: "black"}))
    gt.to_csv(out_dir / f"top_bottle_gt_{session}.csv", index=False)
    return gt, bm, rep


def cut_top_crops(session: str, root: Path, bottle_map_csv: Path, track_dir: Path, crop_dir: Path, k=4, min_gap=6,
                  x_band=(0.15, 0.85), grow=(1.25, 1.55)) -> pd.DataFrame:
    """Up to k crops per bottle from the top camera, from frames where the bottle is well inside the image. The crop
    is the collar circle grown left/up by grow[0]*r and right/down by grow[1]*r, so the stamped shoulder is inside."""
    root, crop_dir = Path(root), Path(crop_dir)
    crop_dir.mkdir(parents=True, exist_ok=True)
    bm = pd.read_csv(bottle_map_csv)
    trk = pd.read_csv(Path(track_dir) / f"{session}_top_chains.csv")
    cap = cv2.VideoCapture(str(find_session_file(session, "video", root, "top")))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    need = {}
    for r in bm.itertuples():
        g = trk[trk.chain.isin([int(x) for x in str(r.chains).split(",")])].copy()
        g = g[(g.cx > x_band[0] * W) & (g.cx < x_band[1] * W)]
        if g.empty:
            continue
        g["q"] = g.sharp
        chosen = []
        for c in g.sort_values("q", ascending=False).itertuples():
            if all(abs(c.frame_idx - o.frame_idx) >= min_gap for o in chosen):
                chosen.append(c)
            if len(chosen) == k:
                break
        for c in chosen:
            need.setdefault(int(c.frame_idx), []).append(dict(Sequence=int(r.Sequence), cx=c.cx, cy=c.cy, r=c.r))
    rows, i, last = [], (min(need) if need else 0), (max(need) if need else -1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    while i <= last and cap.grab():
        if i in need:
            ok, frame = cap.retrieve()
            for w in need[i] if ok else []:
                xa, ya = int(max(0, w["cx"] - grow[0] * w["r"])), int(max(0, w["cy"] - grow[0] * w["r"]))
                xb, yb = int(min(W, w["cx"] + grow[1] * w["r"])), int(min(H, w["cy"] + grow[1] * w["r"]))
                p = crop_dir / f"{session}_{w['Sequence']:06d}_top_{i:07d}.jpg"
                cv2.imwrite(str(p), frame[ya:yb, xa:xb], [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append(dict(session=session, Sequence=w["Sequence"], cam="top", frame_idx=i, crop_path=p.relative_to(root).as_posix()))
        i += 1
    cap.release()
    return pd.DataFrame(rows)


def top_video_labels(results: pd.DataFrame) -> dict:
    """{Sequence: (text, colour)} for the top camera demo: AI decision, tare and year read, operator decision."""
    out = {}
    for r in results.itertuples():
        ai, pr = r.AI_push_or_fill, r.PR_push_or_fill
        col = (0, 200, 0) if ai == "fill" and pr == "fill" else (0, 0, 255) if ai == "fill" else (0, 165, 255)
        tare = "-" if pd.isna(r.AI_tarra) else f"{r.AI_tarra:.1f}"
        year = "-" if pd.isna(r.AI_year) else f"{int(r.AI_year)}"
        out[int(r.Sequence)] = (f"{r.Sequence} AI {ai} ({tare} kg, {year}) op {pr}", col)
    return out


def render_top_video(session: str, root: Path, bottle_map_csv: Path, track_dir: Path, labels: dict, out_path: Path,
                     start_s=60.0, dur_s=45.0, width=960, title="", crf=30):
    """Demo mp4 of the top camera: the circle of every bottle with its label."""
    import shutil, subprocess
    root, out_path = Path(root), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bm = pd.read_csv(bottle_map_csv)
    seq_of = {int(c): int(r.Sequence) for r in bm.itertuples() for c in str(r.chains).split(",")}
    trk = pd.read_csv(Path(track_dir) / f"{session}_top_chains.csv")
    cap = cv2.VideoCapture(str(find_session_file(session, "video", root, "top")))
    fps = cap.get(cv2.CAP_PROP_FPS) or 23.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sc = width / W
    size = (width, int(H * sc) // 2 * 2)
    f0, f1 = int(start_s * fps), int((start_s + dur_s) * fps)
    trk = trk[(trk.frame_idx >= f0 - 3) & (trk.frame_idx <= f1 + 3)]
    by_frame = {f: g for f, g in trk.groupby("frame_idx")}
    keys = np.array(sorted(by_frame))
    ff = shutil.which("ffmpeg")
    if ff is None:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ff = None
    if ff:
        proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                                 "-pix_fmt", "yuv420p", str(out_path)], stdin=subprocess.PIPE)
        write = lambda im: proc.stdin.write(im.tobytes())
    else:
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        write = vw.write
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for i in range(f0, f1):
        ok, fr = cap.read()
        if not ok:
            break
        im = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
        if len(keys):
            k = keys[np.argmin(np.abs(keys - i))]
            if abs(k - i) <= 3:
                for r in by_frame[k].itertuples():
                    seq = seq_of.get(int(r.chain))
                    c = (int(r.cx * sc), int(r.cy * sc))
                    if seq is None or seq not in labels:
                        cv2.circle(im, c, int(r.r * sc), (160, 160, 160), 1, cv2.LINE_AA)
                        continue
                    text, col = labels[seq]
                    cv2.circle(im, c, int(r.r * sc), col, 2, cv2.LINE_AA)
                    org = (max(5, c[0] - int(r.r * sc)), max(20, c[1] - int(r.r * sc) - 8))
                    cv2.putText(im, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(im, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        if title:
            cv2.putText(im, title, (10, size[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        write(im)
    cap.release()
    if ff:
        proc.stdin.close(); proc.wait()
    else:
        vw.release()
    return out_path
