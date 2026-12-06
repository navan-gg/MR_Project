#!/usr/bin/env python3
"""All results on one page: reproduction check, every table, every figure and demo frames.

Builds one self-contained HTML file from a results folder (made by scripts/run_all.sh) and opens
it in the browser. Nothing is recomputed except the demo frames (about a minute per sequence).

Usage:
  python scripts/show_results.py                      # results/local_rerun -> results/local_rerun/index.html
  python scripts/show_results.py --results results/win_rerun
  python scripts/show_results.py --frames 20:288,16:150 --no-open
"""
import argparse
import base64
import html
import json
import os
import subprocess
import sys
import tempfile
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_results  # noqa: E402

FULL = "Pers. + grouping + robust persistent depth + object vote"
BINS = ["v<sub>o</sub>/v<sub>c</sub> &lt; 0.5", "0.5&ndash;0.9", "0.9&ndash;1.1", "&gt; 1.1"]
# demo frames: (sequence, frame, what it shows)
FRAMES = [(20, 288, "Slow lead car at 8 m/s (v_o/v_c = 0.6): the epipolar test cannot see it; "
                    "false alarms on dark vegetation (report Fig. 2, middle)"),
          (20, 803, "Ego car creeping in a queue: the depth test's worst false alarms (report Fig. 2, top)"),
          (16, 150, "A stopped car ahead: it should stay grey")]

# Table 1 of the report, plus the alternatives: (row, file, method, learned tracker or None)
MAIN = [
    ("Geometric methods, KLT tracks", None, None, None),
    ("(a) Epipolar, frames (t, t+1)", "lidar/results.json", "Epipolar (2 frames)", None),
    ("(b) Epipolar, frames (t, t+2)", "lidar/results.json", "Epipolar, gap 2", None),
    ("(c) Epipolar, frames (t, t+4)", "lidar/results.json", "Epipolar, gap 4", None),
    ("(d) Persistence, N = 5", "lidar/results.json", "Persistence (5 frames)", None),
    ("(e) Persistence + grouping", "lidar/results.json", "Persistence (5) + grouping", None),
    ("(f) Depth test only + grouping (mid-term noise model)", "lidar/results.json", "Depth test only (gap 4) + grouping", None),
    ("(g) (e) + depth (mid-term noise model)", "lidar/results.json", "Pers. (5) + grouping + depth", None),
    ("(h) (e) + robust depth", "lidar/results.json", "Pers. + grouping + robust depth", None),
    ("(i) (e) + robust persistent depth", "lidar/results.json", "Pers. + grouping + robust persistent depth", None),
    ("(j) Full pipeline: (i) + object vote", "lidar/results.json", FULL, None),
    ("(k) Full pipeline with the essential matrix", "lidar/essential/results.json", FULL, None),
    ("Learned classifier, KLT tracks", None, None, None),
    ("(l) Learned, no geometry", "lidar/learned.json", "Learned, no geometry", "klt"),
    ("(m) Learned + geometry", "lidar/learned.json", "Learned + geometry", "klt"),
    ("(n) Learned, no geometry, no image position", "lidar/learned_nopos.json", "Learned, no geometry", "klt"),
    ("(o) Learned + geometry, no image position", "lidar/learned_nopos.json", "Learned + geometry", "klt"),
    ("CoTracker3 tracks", None, None, None),
    ("(p) Full pipeline", "lidar/cotracker/results.json", FULL, None),
    ("(q) Learned + geometry", "lidar/learned.json", "Learned + geometry", "cotracker"),
    ("Alternatives that did not help", None, None, None),
    ("Epipolar (t, t+1), essential matrix", "lidar/essential/results.json", "Epipolar (2 frames)", None),
    ("Persistence + grouping, essential matrix", "lidar/essential/results.json", "Persistence (5) + grouping", None),
    ("Kundu et al. flow-vector bound, 2 frames", "lidar/kundu/results.json", "Kundu: epipolar + FVB (OXTS, 2 frames)", None),
    ("Kundu et al. flow-vector bound, gap 4", "lidar/kundu/results.json", "Kundu: epipolar + FVB (OXTS, gap 4)", None),
    ("Kundu et al., persistence + grouping", "lidar/kundu/results.json", "Kundu: persistence (5) + grouping", None),
    ("Three-view transfer (t, t+2, t+4)", "lidar/trifocal/results.json", "Trifocal transfer (t, t+2, t+4)", None),
    ("Three-view transfer + grouping", "lidar/trifocal/results.json", "Trifocal transfer + grouping", None),
    ("Three-view transfer in the full pipeline", "lidar/trifocal/results.json", "Trifocal + grouping + robust persistent depth + object vote", None),
    ("Full pipeline with LiDAR depth in the depth test", "lidar/depth_lidar/results.json", FULL, None),
]
LEAD = [
    ("Epipolar (t, t+1)", "lidar/results.json", "Epipolar (2 frames)", None),
    ("Persistence + grouping", "lidar/results.json", "Persistence (5) + grouping", None),
    ("Kundu et al., persistence + grouping", "lidar/kundu/results.json", "Kundu: persistence (5) + grouping", None),
    ("Three-view transfer + grouping", "lidar/trifocal/results.json", "Trifocal transfer + grouping", None),
    ("Robust persistent depth + grouping + vote", "lidar/results.json", "Robust persistent depth + grouping + object vote", None),
    ("Full pipeline", "lidar/results.json", FULL, None),
    ("Full pipeline, essential matrix", "lidar/essential/results.json", FULL, None),
    ("Learned + geometry, no position", "lidar/learned_nopos.json", "Learned + geometry", "klt"),
]
STEREO = [
    ("Epipolar (t, t+1)", "results.json", "lidar/results.json", "Epipolar (2 frames)", None),
    ("Persistence + grouping", "results.json", "lidar/results.json", "Persistence (5) + grouping", None),
    ("Full pipeline", "results.json", "lidar/results.json", FULL, None),
    ("Learned + geometry", "learned.json", "lidar/learned.json", "Learned + geometry", "klt"),
    ("Learned + geometry, no position", "learned_nopos.json", "lidar/learned_nopos.json", "Learned + geometry", "klt"),
]
FIGURES = [
    ("Precision-recall over &tau; and lead-vehicle recall, geometric methods (KLT, LiDAR labels)",
     ["lidar/pr_curves.pdf", "lidar/lead_recall.pdf"]),
    ("Learned classifier without image position: precision-recall and lead-vehicle detection",
     ["lidar/learned_pr_nopos.pdf", "lidar/learned_lead_nopos.pdf"]),
    ("Same geometric methods on CoTracker3 tracks", ["lidar/cotracker/pr_curves.pdf", "lidar/cotracker/lead_recall.pdf"]),
    ("Failure cases of the full pipeline (green found, red false alarm, blue missed)", ["lidar/failure_cases.png"]),
    ("Simulation: the lead vehicle's apparent depth and Sampson distance, and the three-view transfer error",
     ["synthetic_depth.pdf", "synthetic_trifocal.pdf"]),
]

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1d2228}
main{max-width:1180px;margin:0 auto;padding:24px 20px 60px}
h1{font-size:26px;margin:8px 0 4px} h2{font-size:19px;margin:36px 0 8px;padding-top:8px;border-top:1px solid #dde1e6}
p.lead{color:#4a535e;margin:4px 0 16px;line-height:1.5} .note{color:#5b6570;font-size:13px;line-height:1.5}
nav a{margin-right:14px;font-size:14px;color:#2457a6;text-decoration:none}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:16px 0}
.card{background:#fff;border:1px solid #dde1e6;border-radius:8px;padding:12px 14px}
.card b{display:block;font-size:26px;margin-top:4px} .card span{font-size:13px;color:#5b6570}
table{border-collapse:collapse;width:100%;background:#fff;font-size:13px;margin:8px 0;border:1px solid #dde1e6}
th,td{padding:5px 8px;border-bottom:1px solid #eceff2;text-align:right;white-space:nowrap}
th{background:#eef1f5;font-weight:600} td:first-child,th:first-child{text-align:left;white-space:normal}
tr.sec td{background:#f3f5f8;font-weight:600;color:#3a4450}
.ok{color:#1d7a3a;font-weight:600} .bad{color:#b42318;font-weight:600} .miss{color:#8a6d00}
.best{font-weight:700} figure{margin:12px 0;background:#fff;border:1px solid #dde1e6;border-radius:8px;padding:10px}
figure img{max-width:100%;display:block;margin:0 auto} figcaption{font-size:13px;color:#4a535e;margin-top:6px}
.row{display:flex;gap:8px;flex-wrap:wrap} .row img{flex:1 1 380px;min-width:0;max-width:100%}
.wrap{overflow-x:auto}
"""


def load(root, f, cache={}):
    p = os.path.join(root, f)
    if p not in cache:
        try:
            cache[p] = json.load(open(p))
        except OSError:
            cache[p] = None
    return cache[p]


def row_of(root, f, method, tracker):
    d = load(root, f)
    try:
        return d["trackers"][tracker]["table"][method] if tracker else d["table"][method]
    except (TypeError, KeyError):
        return None


def lead_of(root, f, method, tracker):
    d = load(root, f)
    try:
        return d["trackers"][tracker]["table"][method]["lead"] if tracker else d["lead"][method]
    except (TypeError, KeyError):
        return None


def num(v, fmt="{:.3f}"):
    try:
        if v is None or v != v:
            return "&ndash;"
        return fmt.format(v)
    except (TypeError, ValueError):
        return "&ndash;"


def img_tag(path, width=None):
    """PNG/JPG as base64; a PDF is rendered to PNG first (pdftoppm)."""
    if not os.path.exists(path):
        return f'<p class="note miss">missing: {html.escape(os.path.relpath(path))}</p>'
    if path.endswith(".pdf"):
        with tempfile.TemporaryDirectory() as t:
            out = os.path.join(t, "fig")
            subprocess.run(["pdftoppm", "-png", "-r", "130", "-singlefile", path, out], check=True)
            data = open(out + ".png", "rb").read()
    else:
        data = open(path, "rb").read()
    mime = "jpeg" if path.endswith((".jpg", ".jpeg")) else "png"
    style = f' style="max-width:{width}"' if width else ""
    return f'<img{style} src="data:image/{mime};base64,{base64.b64encode(data).decode()}">'


def section_check(root):
    rows, n = [], {"OK": 0, "DIFF": 0, "missing": 0}
    for name, f, path, want, dec in check_results.CHECKS:
        try:
            got = float(check_results.get(load(root, f), path))
            st = "OK" if round(got, dec) == round(want, dec) else "DIFF"
            got_s = f"{got:.{dec}f}"
        except (TypeError, KeyError, IndexError, ValueError):
            st, got_s = "missing", "&ndash;"
        n[st] += 1
        cls = {"OK": "ok", "DIFF": "bad", "missing": "miss"}[st]
        rows.append(f"<tr><td>{html.escape(name)}</td><td>{want:.{dec}f}</td><td>{got_s}</td>"
                    f'<td class="{cls}">{st}</td><td class="note">{f}</td></tr>')
    head = ("<table><tr><th>Report item</th><th>Report</th><th>This run</th><th></th><th>File</th></tr>"
            + "".join(rows) + "</table>")
    return n, head


def section_main(root):
    out = ["<div class='wrap'><table><tr><th>Method (test sequences 10&ndash;20, LiDAR labels)</th><th>&tau; / &kappa;</th>"
           "<th>P</th><th>R</th><th>F1</th><th>AP</th><th>Mismatches flagged</th><th>Static flagged</th></tr>"]
    for name, f, m, tr in MAIN:
        if f is None:
            out.append(f"<tr class='sec'><td colspan=8>{name}</td></tr>")
            continue
        r = row_of(root, f, m, tr)
        if r is None:
            out.append(f"<tr><td>{name}</td><td colspan=7 class='miss'>not run yet ({f})</td></tr>")
            continue
        no_tau = r.get("kappa") and (r.get("AP") is None or r.get("AP") != r.get("AP"))  # depth test only
        tk = "&ndash;" if tr else (("&ndash;" if no_tau else num(r.get('tau'), '{:.3g}'))
                                   + f" / {num(r.get('kappa'), '{:.0f}')}")
        f1 = num(r.get("F1"))
        if m == FULL and "essential" in f or (tr == "klt" and m == "Learned + geometry" and "nopos" not in f):
            f1 = f"<span class='best'>{f1}</span>"
        static = r.get("static_flagged")
        out.append(f"<tr><td>{name}</td><td>{tk}</td><td>{num(r.get('P'))}</td><td>{num(r.get('R'))}</td>"
                   f"<td>{f1}</td><td>{num(r.get('AP'))}</td><td>{num(r.get('mism_flagged'), '{:.2f}')}</td>"
                   f"<td>{num(None if static is None else 100 * static, '{:.1f}%')}</td></tr>")
    return "".join(out) + "</table></div>"


def section_lead(root):
    out = ["<div class='wrap'><table><tr><th>Method</th>" + "".join(f"<th>{b}</th>" for b in BINS) + "</tr>"]
    for name, f, m, tr in LEAD:
        bins = lead_of(root, f, m, tr)
        if not bins:
            out.append(f"<tr><td>{name}</td><td colspan=4 class='miss'>not run yet</td></tr>")
            continue
        out.append(f"<tr><td>{name}</td>" + "".join(
            f"<td>{num(b.get('R'), '{:.2f}')} / {num(b.get('obj_det'), '{:.2f}')}</td>" for b in bins) + "</tr>")
    return "".join(out) + "</table></div>"


def section_ablation(root):
    d = load(root, "lidar/learned_ablation.json")
    if not d:
        return "<p class='miss'>not run yet (lidar/learned_ablation.json)</p>"
    names = {"none (full model)": "All inputs (no position)", "epipolar": "&minus; epipolar scores",
             "depth": "&minus; depth (scores and stereo)", "flow": "&minus; flow",
             "neighbours": "&minus; neighbourhood context"}
    out = ["<table><tr><th>Inputs</th><th># inputs</th><th>P</th><th>R</th><th>F1</th><th>AP</th>"
           "<th>Lead R, v<sub>o</sub>/v<sub>c</sub> 0.5&ndash;0.9</th></tr>"]
    for k, r in d["drop"].items():
        out.append(f"<tr><td>{names.get(k, k)}</td><td>{r.get('n_inputs', '')}</td><td>{num(r['P'])}</td>"
                   f"<td>{num(r['R'])}</td><td>{num(r['F1'])}</td><td>{num(r['AP'])}</td>"
                   f"<td>{num(r['lead_R'][1], '{:.2f}')}</td></tr>")
    for n_seq, runs in d.get("train_size", {}).items():
        f1 = [r["F1"] for r in runs]
        ap = [r["AP"] for r in runs]
        mean = lambda v: sum(v) / len(v)  # noqa: E731
        sd = lambda v: (sum((x - mean(v)) ** 2 for x in v) / max(len(v) - 1, 1)) ** 0.5  # noqa: E731
        out.append(f"<tr><td>Trained on {n_seq} of the 10 tuning sequences" + (f" (mean of {len(runs)} draws)" if len(runs) > 1 else "") + "</td><td></td>"
                   f"<td></td><td></td><td>{mean(f1):.3f} &plusmn; {sd(f1):.3f}</td>"
                   f"<td>{mean(ap):.3f} &plusmn; {sd(ap):.3f}</td><td></td></tr>")
    return "".join(out) + "</table>"


def section_stereo(root):
    out = ["<table><tr><th>Method (KLT)</th><th>F1, stereo labels (mid-term)</th><th>F1, LiDAR labels</th></tr>"]
    for name, fs, fl, m, tr in STEREO:
        a, b = row_of(root, fs, m, tr), row_of(root, fl, m, tr)
        out.append(f"<tr><td>{name}</td><td>{num(a and a['F1'])}</td><td>{num(b and b['F1'])}</td></tr>")
    return "".join(out) + "</table>"


def section_stopped(root):
    d = load(root, "stopped_lead.json")
    if not d:
        return "<p class='miss'>not run yet (stopped_lead.json)</p>"
    out = ["<table><tr><th>Learned model</th><th>Points flagged on stopped cars ahead (test sequences)</th></tr>"]
    for k, v in d["scores"].items():
        out.append(f"<tr><td>{html.escape(k)}</td><td>{100 * v['flagged_test']:.1f}% of {v['n_points_test']}</td></tr>")
    return "".join(out) + "</table>"


def section_trackers(root):
    d = load(root, "lidar/learned.json")
    if not d:
        return ""
    out = ["<table><tr><th>Tracker</th><th>Points per frame</th><th>Median track length (per point)</th>"
           "<th>Static Sampson distance, median over all 21 sequences (px&sup2;)</th></tr>"]
    for tr, name in [("klt", "KLT"), ("cotracker", "CoTracker3")]:
        s = d["trackers"].get(tr, {}).get("stats")
        if s:
            out.append(f"<tr><td>{name}</td><td>{s['points_per_frame']:.0f}</td>"
                       f"<td>{s['point_track_len_median']:.0f} frames</td><td>{s['static_sampson_median']:.4f}</td></tr>")
    return "".join(out) + "</table>"


def demo_frames(root, frames):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import demo
    out = []
    by_seq = {}
    for s, f, why in frames:
        by_seq.setdefault(s, []).append((f, why))
    for s, items in by_seq.items():
        print(f"demo frames: loading seq {s}...", flush=True)
        sd = demo.Sequence(s, "klt", root)
        for f, why in items:
            plt.figure(figsize=(16, 2.6 * ((len(sd.panels) + 2) // 2) + 0.6))
            demo.draw(sd, int(sd.frames[abs(sd.frames - f).argmin()]), "klt")
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as t:
                plt.savefig(t.name, dpi=80)
            plt.close("all")
            out.append(f"<figure>{img_tag(t.name)}<figcaption><b>Sequence {s}, frame {f}.</b> "
                       f"{html.escape(why)}</figcaption></figure>")
            os.unlink(t.name)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.environ.get("MR_RESULTS", os.path.join(HERE, "..", "results", "local_rerun")))
    ap.add_argument("--frames", help="demo frames as seq:frame,seq:frame (default: a fixed set)")
    ap.add_argument("--no-demo", action="store_true", help="skip the demo frames (fast)")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    ap.add_argument("--out", help="output HTML (default <results>/index.html)")
    a = ap.parse_args()
    root = a.results
    frames = FRAMES if not a.frames else [(int(p.split(":")[0]), int(p.split(":")[1]), "")
                                          for p in a.frames.split(",")]
    n, check = section_check(root)
    full = row_of(root, "lidar/results.json", FULL, None) or {}
    ess = row_of(root, "lidar/essential/results.json", FULL, None) or {}
    epi = row_of(root, "lidar/results.json", "Epipolar (2 frames)", None) or {}
    lrn = row_of(root, "lidar/learned_nopos.json", "Learned + geometry", "klt") or {}
    cards = "".join(f"<div class='card'><span>{t}</span><b>{num(v)}</b><span>F1, test sequences</span></div>"
                    for t, v in [("Epipolar test (t, t+1)", epi.get("F1")),
                                 ("Full geometric pipeline, F", full.get("F1")),
                                 ("Full pipeline, essential matrix", ess.get("F1")),
                                 ("Learned + geometry, no image position", lrn.get("F1"))])
    status = os.path.join(root, "logs", "status")
    running = os.path.exists(status) and "all done" not in open(status).read()
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MR Project Results</title>
<style>{CSS}</style></head><body><main>
<h1>Moving Object Detection from Epipolar Violations: all results</h1>
<p class="lead">Team MoldOonks (Navanshu Gupta, Satvik Shrivastava). KITTI tracking; thresholds and models chosen on
sequences 0&ndash;9, every number below on the test sequences 10&ndash;20, against LiDAR-based ground truth unless
stated. Results folder: <code>{html.escape(os.path.abspath(root))}</code>.
{'<b class="miss">The run is still in progress; missing rows fill in when it finishes.</b>' if running else ''}</p>
<nav><a href="#check">Reproduction check</a><a href="#main">All methods</a><a href="#lead">Car in front</a>
<a href="#ablation">Learned-model ablation</a><a href="#labels">Labels</a><a href="#figures">Figures</a>
<a href="#demo">Demo frames</a></nav>
<div class="cards">{cards}</div>

<h2 id="check">Reproduction check: {n['OK']} of {len(check_results.CHECKS)} report numbers match</h2>
<p class="note">Each number printed in the final report next to the value in this results folder
({n['DIFF']} differ, {n['missing']} not computed yet).</p>{check}

<h2 id="main">All methods</h2>
<p class="note">&tau; is the Sampson threshold (px&sup2;) and &kappa; the depth-test threshold, both chosen for the
best F1 on sequences 0&ndash;9. AP is over &tau; for geometric methods and over the classifier score for learned
ones. Mismatches flagged: fraction of labelled wrong tracks flagged (lower is better).</p>{section_main(root)}
<p class="note">Trackers compared:</p>{section_trackers(root)}

<h2 id="lead">The car in front</h2>
<p class="note">Lead vehicle (moving car, van or truck in our lane, 0&ndash;40 m ahead): point recall / fraction of
lead object-frames detected (at least 25% of its points flagged), per speed ratio v<sub>o</sub>/v<sub>c</sub>.
The epipolar test is blind below 0.9; the depth test recovers it.</p>{section_lead(root)}
<p class="note">Stopped cars ahead (should not be flagged):</p>{section_stopped(root)}

<h2 id="ablation">Learned-model ablation</h2>
<p class="note">Learned + geometry without image position, one input group removed at a time, and trained on
fewer sequences.</p>{section_ablation(root)}

<h2 id="labels">Stereo against LiDAR ground truth</h2>
<p class="note">The mid-term labels used SGBM stereo, as does the depth test, which flattered it.</p>{section_stereo(root)}

<h2 id="figures">Figures</h2>
{''.join(f"<figure><div class='row'>{''.join(img_tag(os.path.join(root, p)) for p in ps)}</div><figcaption>{c}</figcaption></figure>" for c, ps in FIGURES)}

<h2 id="demo">Demo frames</h2>
<p class="note">Every model on the same frame. Green: moving point found; red: false alarm; blue: moving point
missed; grey: static. Ground truth panel: magenta lead vehicle, orange other moving. Run
<code>python scripts/demo.py --seq S --frame F</code> to step through any sequence.</p>
{'' if a.no_demo else demo_frames(root, frames)}
</main></body></html>"""
    out = a.out or os.path.join(root, "index.html")
    open(out, "w").write(page)
    print(f"wrote {os.path.abspath(out)} ({os.path.getsize(out) / 1e6:.1f} MB)")
    if not a.no_open:
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
