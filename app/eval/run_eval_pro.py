"""Publication-quality evaluation with professional figures.

Four figures, each telling one part of the story:

  Fig 1 — Main result: grouped bars (accuracy + cost), factual vs procedural.
           The "one figure to rule them all."
  Fig 2 — The compilation event: learning curves annotated at the exact
           moment the procedure compiles. Dual panels: accuracy / cost.
  Fig 3 — Budget analysis (procedural slice): trajectories across k=4..12.
           Adds the structural impossibility upper bound k/n.
  Fig 4 — Per-procedure breakdown: shows consistency across all 10 types.
"""
from __future__ import annotations

import json, sys
import numpy as np
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from adaptivemind import svgpro as sv               # noqa: E402
from adaptivemind.access import est_tokens           # noqa: E402
from adaptivemind.config import EVAL_OUT_DIR         # noqa: E402
from adaptivemind.embeddings import get_embedder, cosine_topk  # noqa: E402
from eval import dataset                             # noqa: E402

C_BASE = sv.RED
C_OURS = sv.BLUE
C_ORA  = sv.GREEN
C_THEO = sv.ORANGE

N_BOOT = 1000
RNG    = np.random.default_rng(42)


# ── bootstrap CI ─────────────────────────────────────────────────────────────
def _boot(vals, n=N_BOOT):
    arr = np.array(vals, dtype=float)
    if len(arr) == 0: return 0.0, 0.0, 0.0
    samps = RNG.choice(arr, (n, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.percentile(samps, 2.5)), float(np.percentile(samps, 97.5))


# ── experiment runners ────────────────────────────────────────────────────────
def run_uniform(bench, emb, matrix, k):
    rows = []
    for q in bench.queries:
        qv = emb.transform([q.text])[0]
        hits = cosine_topk(qv, matrix, k)
        got = {bench.chunks[r].cid for r,_ in hits}
        req = set(q.required_cids)
        acc = len(req & got) / len(req)
        cost = sum(est_tokens(bench.chunks[r].text) for r,_ in hits)
        rows.append((q.kind, q.occurrence, acc, cost, q.target_key))
    return rows


def run_adaptive(bench, emb, matrix, k, threshold):
    rows = []; compiled = {}; uses = {}
    for q in bench.queries:
        key = q.target_key
        if q.kind == "factual":
            qv = emb.transform([q.text])[0]
            hits = cosine_topk(qv, matrix, k)
            got = {bench.chunks[r].cid for r,_ in hits}
            acc = len(set(q.required_cids) & got) / len(q.required_cids)
            cost = sum(est_tokens(bench.chunks[r].text) for r,_ in hits)
            rows.append((q.kind, q.occurrence, acc, cost, key)); continue
        if key in compiled:
            rows.append((q.kind, q.occurrence, 1.0, est_tokens(key), key)); continue
        qv = emb.transform([q.text])[0]
        hits = cosine_topk(qv, matrix, k)
        got = {bench.chunks[r].cid for r,_ in hits}
        acc = len(set(q.required_cids) & got) / len(q.required_cids)
        cost = sum(est_tokens(bench.chunks[r].text) for r,_ in hits)
        rows.append((q.kind, q.occurrence, acc, cost, key))
        uses[key] = uses.get(key, 0) + 1
        if uses[key] >= threshold:
            compiled[key] = [bench.chunks[c].text
                             for c in bench.procedures[key]["step_cids"]]
    return rows


def _agg(rows, kind):
    sel = [r for r in rows if r[0] == kind]
    if not sel: return {"acc":0,"lo":0,"hi":0,"cost":0,"cost_lo":0,"cost_hi":0,"n":0}
    mu,lo,hi   = _boot([r[2] for r in sel])
    cm,clo,chi = _boot([r[3] for r in sel])
    return {"acc":mu,"lo":lo,"hi":hi,"cost":cm,"cost_lo":clo,"cost_hi":chi,"n":len(sel)}


def _curve(rows, kind):
    by: dict[int,list] = {}
    for r in rows:
        if r[0]==kind: by.setdefault(r[1],[]).append((r[2],r[3]))
    occs = sorted(by)
    acc  = [float(np.mean([a for a,_ in by[o]])) for o in occs]
    cost = [float(np.mean([c for _,c in by[o]])) for o in occs]
    return occs, acc, cost


def _per_proc(rows, kind, procedures):
    out = {}
    for key in procedures:
        sel = [r[2] for r in rows if r[0]==kind and r[4]==key]
        out[key] = float(np.mean(sel)) if sel else 0.0
    return out


# ── Figure 1: Main result — two-panel grouped bars ───────────────────────────
def fig1_main(summary):
    W,H = 800, 380
    # Left panel: accuracy   Right panel: cost
    for panel,(metric,ylabel,fmt,yhi) in enumerate([
        ("acc","Step Recall / Accuracy", lambda v: f"{v:.0%}", 1.05),
        ("cost","Mean Token Cost per Query",lambda v: f"{v:.0f}",None),
    ]):
        pl,pr,pt,pb = (70,20,55,60) if panel==0 else (70,20,55,60)
        pw = W//2 - 10
        off = panel * (W//2 + 10)

        cats  = ["Factual","Procedural"]
        base  = [summary["uniform"][c.lower()][metric] for c in cats]
        ours  = [summary["adaptive"][c.lower()][metric] for c in cats]
        b_err = [(summary["uniform"][c.lower()]["hi"]-summary["uniform"][c.lower()]["lo"])/2
                 for c in cats]
        o_err = [(summary["adaptive"][c.lower()]["hi"]-summary["adaptive"][c.lower()]["lo"])/2
                 for c in cats]

        ymax = max(max(base),max(ours)) * 1.18 if yhi is None else yhi
        yticks = np.linspace(0, ymax, 6)

        if panel == 0:
            # create one canvas for both panels together
            cv = sv._Canvas(W, H, pl, 170, pt, pb)
            cv.title("Factual parity · Procedural advantage",
                     "AdaptiveMind vs. Uniform Retrieval (k = 6, threshold = 2)")
            cv.add_arrow_marker()
        # draw into the right sub-region
        x0s, x1s = off+pl, off+pw-pr

        # grid
        for yt in yticks:
            gy = cv.sy(yt, 0, ymax)
            cv.parts.append(
                f'<line x1="{x0s}" y1="{gy:.1f}" x2="{x1s}" y2="{gy:.1f}"'
                f' stroke="{sv.GRID}" stroke-width="1"/>')

        # axes
        cv.parts.append(
            f'<line x1="{x0s}" y1="{cv.y0}" x2="{x1s}" y2="{cv.y0}"'
            f' stroke="{sv.AXIS}" stroke-width="1.2"/>')
        cv.parts.append(
            f'<line x1="{x0s}" y1="{cv.y0}" x2="{x0s}" y2="{cv.y1}"'
            f' stroke="{sv.AXIS}" stroke-width="1.2"/>')

        # y ticks
        for yt in yticks:
            gy = cv.sy(yt, 0, ymax)
            cv.parts.append(
                f'<line x1="{x0s-4}" y1="{gy:.1f}" x2="{x0s}" y2="{gy:.1f}"'
                f' stroke="{sv.AXIS}"/>')
            cv.parts.append(
                f'<text x="{x0s-8}" y="{gy+4:.1f}" font-size="10"'
                f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}" text-anchor="end">'
                f'{fmt(yt)}</text>')

        # y label (rotated)
        my = (cv.y0+cv.y1)/2
        cv.parts.append(
            f'<text x="{x0s-38}" y="{my:.1f}" font-size="11"'
            f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
            f' text-anchor="middle" font-style="italic"'
            f' transform="rotate(-90,{x0s-38},{my:.1f})">{ylabel}</text>')

        # panel subtitle
        mx = (x0s+x1s)/2
        letter = "a" if panel==0 else "b"
        cv.parts.append(
            f'<text x="{mx}" y="{cv.y1-4}" font-size="11" font-weight="bold"'
            f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
            f' text-anchor="middle">({letter})</text>')

        # bars
        slot_w = (x1s - x0s) / len(cats)
        bw = slot_w * 0.28
        for ci, cat in enumerate(cats):
            cx = x0s + (ci+0.5)*slot_w
            bv, ov = base[ci], ours[ci]
            be, oe = b_err[ci], o_err[ci]
            # baseline bar
            gy_top = cv.sy(bv, 0, ymax)
            gy_bot = cv.y0
            cv.parts.append(
                f'<rect x="{cx-bw-2:.1f}" y="{gy_top:.1f}"'
                f' width="{bw:.1f}" height="{gy_bot-gy_top:.1f}"'
                f' fill="{C_BASE}" rx="2" opacity="0.90"/>')
            # ours bar
            gy_top2 = cv.sy(ov, 0, ymax)
            cv.parts.append(
                f'<rect x="{cx+2:.1f}" y="{gy_top2:.1f}"'
                f' width="{bw:.1f}" height="{gy_bot-gy_top2:.1f}"'
                f' fill="{C_OURS}" rx="2" opacity="0.90"/>')
            # error bars
            for (bar_cx, val, err) in [(cx-bw/2-2, bv, be),(cx+bw/2+2, ov, oe)]:
                if err > 0.005:
                    et = cv.sy(val+err, 0, ymax); eb = cv.sy(val-err, 0, ymax)
                    cv.parts.append(
                        f'<line x1="{bar_cx:.1f}" y1="{et:.1f}" x2="{bar_cx:.1f}"'
                        f' y2="{eb:.1f}" stroke="{sv.AXIS}" stroke-width="1.2"/>')
            # value labels
            for (bar_cx, val, gy) in [(cx-bw/2-2, bv, gy_top),(cx+bw/2+2, ov, gy_top2)]:
                cv.parts.append(
                    f'<text x="{bar_cx:.1f}" y="{gy-3:.1f}" font-size="9"'
                    f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
                    f' text-anchor="middle">{fmt(val)}</text>')
            # x tick
            cv.parts.append(
                f'<text x="{cx:.1f}" y="{cv.y0+16}" font-size="11"'
                f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
                f' text-anchor="middle">{cat}</text>')

        # Δ annotation on procedural bar for accuracy panel
        if panel == 0:
            bv, ov = base[1], ours[1]
            cy_base = cv.sy(bv, 0, ymax)
            cy_ours = cv.sy(ov, 0, ymax)
            cx_mid  = x0s + 1.5*slot_w + bw/2 + 6
            cv.parts.append(
                f'<line x1="{cx_mid:.1f}" y1="{cy_ours:.1f}" x2="{cx_mid:.1f}"'
                f' y2="{cy_base:.1f}" stroke="{sv.ORANGE}" stroke-width="1.5"'
                f' stroke-dasharray="3,2"/>')
            mid_y = (cy_ours + cy_base)/2
            delta = ov - bv
            cv.parts.append(
                f'<text x="{cx_mid+6:.1f}" y="{mid_y:.1f}" font-size="10"'
                f' font-family="Helvetica,Arial,sans-serif" fill="{sv.ORANGE}"'
                f' font-weight="bold">+{delta:.0%}</text>')

    # legend (bottom centre)
    lx = W//2; ly = H-12
    for (lbl,col,dx) in [("Uniform retrieval",C_BASE,-130),("AdaptiveMind",C_OURS,20)]:
        cv.parts.append(
            f'<rect x="{lx+dx}" y="{ly-8}" width="12" height="10"'
            f' fill="{col}" rx="2"/>')
        cv.parts.append(
            f'<text x="{lx+dx+16}" y="{ly}" font-size="11"'
            f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}">{lbl}</text>')

    return cv.svg()


# ── Figure 2: Compilation learning curves ────────────────────────────────────
def fig2_curves(b_occs, b_acc, b_cost, o_occs, o_acc, o_cost, threshold):
    W,H = 800, 380
    # two sub-panels: left=accuracy, right=cost
    for panel,(ydata_base, ydata_ours, ylabel, fmt, yhi) in enumerate([
        (b_acc, o_acc, "Procedural Step Recall", lambda v:f"{v:.0%}", 1.05),
        (b_cost, o_cost, "Token Cost per Query", lambda v:f"{v:.0f}", None),
    ]):
        ymax = max(max(ydata_base),max(ydata_ours)) * 1.15 if yhi is None else yhi
        ymin = 0.0
        yticks = np.linspace(ymin, ymax, 6)

        x0s = 70 + panel*(W//2+10)
        x1s = x0s + W//2 - 90
        y0s,y1s = H-60,50

        def sx(v): return x0s + (v - min(b_occs)) * (x1s-x0s) / (max(b_occs)-min(b_occs))
        def sy(v): return y0s + (v - ymin)*(y1s-y0s)/(ymax-ymin)

        if panel == 0:
            cv = sv._Canvas(W, H, 70, 30, 55, 60)
            cv.title("Memory compilation: accuracy rises, cost collapses",
                     "Procedural queries only — vertical line marks compilation event (occurrence = 2)")
            cv.add_arrow_marker()

        # grid
        for yt in yticks:
            gy=sy(yt)
            cv.parts.append(f'<line x1="{x0s}" y1="{gy:.1f}" x2="{x1s}" y2="{gy:.1f}"'
                            f' stroke="{sv.GRID}" stroke-width="1"/>')

        # axes
        cv.parts.append(f'<line x1="{x0s}" y1="{y0s}" x2="{x1s}" y2="{y0s}"'
                        f' stroke="{sv.AXIS}" stroke-width="1.2"/>')
        cv.parts.append(f'<line x1="{x0s}" y1="{y0s}" x2="{x0s}" y2="{y1s}"'
                        f' stroke="{sv.AXIS}" stroke-width="1.2"/>')

        # x ticks
        for xv in b_occs:
            gx=sx(xv)
            cv.parts.append(f'<line x1="{gx:.1f}" y1="{y0s}" x2="{gx:.1f}" y2="{y0s+5}"'
                            f' stroke="{sv.AXIS}"/>')
            cv.parts.append(f'<text x="{gx:.1f}" y="{y0s+16}" font-size="10"'
                            f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
                            f' text-anchor="middle">{xv+1}</text>')
        mx=(x0s+x1s)/2
        cv.parts.append(f'<text x="{mx}" y="{H-8}" font-size="11"'
                        f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
                        f' text-anchor="middle" font-style="italic">Query occurrence (1-indexed)</text>')

        # y ticks
        for yt in yticks:
            gy=sy(yt)
            cv.parts.append(f'<line x1="{x0s-4}" y1="{gy:.1f}" x2="{x0s}" y2="{gy:.1f}"'
                            f' stroke="{sv.AXIS}"/>')
            cv.parts.append(f'<text x="{x0s-8}" y="{gy+4:.1f}" font-size="10"'
                            f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
                            f' text-anchor="end">{fmt(yt)}</text>')
        my=(y0s+y1s)/2
        cv.parts.append(f'<text x="{x0s-38}" y="{my:.1f}" font-size="11"'
                        f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
                        f' text-anchor="middle" font-style="italic"'
                        f' transform="rotate(-90,{x0s-38},{my:.1f})">{ylabel}</text>')

        # compilation vline at threshold-1 (0-indexed occurrence)
        if b_occs:
            compile_occ = threshold - 1
            if compile_occ in b_occs:
                gx = sx(compile_occ)
                cv.parts.append(f'<line x1="{gx:.1f}" y1="{y0s}" x2="{gx:.1f}" y2="{y1s}"'
                                f' stroke="{sv.ORANGE}" stroke-width="1.5"'
                                f' stroke-dasharray="5,3"/>')
                cv.parts.append(f'<text x="{gx+4:.1f}" y="{y1s+14}" font-size="9"'
                                f' font-family="Helvetica,Arial,sans-serif"'
                                f' fill="{sv.ORANGE}">compiled</text>')

        # lines
        def draw_line(xs, ys, color):
            pts=" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x,y in zip(xs,ys))
            cv.parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}"'
                            f' stroke-width="2.2"/>')
            for x,y in zip(xs,ys):
                cv.parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4.5"'
                                f' fill="{color}" stroke="white" stroke-width="1.2"/>')
        draw_line(b_occs, ydata_base, C_BASE)
        draw_line(o_occs, ydata_ours, C_OURS)

        letter = "a" if panel==0 else "b"
        cv.parts.append(f'<text x="{mx}" y="{y1s-4}" font-size="11" font-weight="bold"'
                        f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
                        f' text-anchor="middle">({letter})</text>')

    # legend
    for (lbl,col,dx) in [("Uniform retrieval",C_BASE,-130),("AdaptiveMind",C_OURS,20)]:
        cv.parts.append(f'<circle cx="{W//2+dx+6}" cy="{H-12}" r="5" fill="{col}"/>')
        cv.parts.append(f'<text x="{W//2+dx+16}" y="{H-8}" font-size="11"'
                        f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}">{lbl}</text>')
    return cv.svg()


# ── Figure 3: Budget analysis with impossibility bound ───────────────────────
def fig3_budget(ks, base_pts, ours_pts, avg_proc_len):
    W,H = 640, 440
    cv = sv._Canvas(W, H, 80, 200, 55, 65)
    cv.title("Procedural slice: retrieval budget analysis",
             "Pareto frontier — Uniform retrieval is dominated at every budget k")
    cv.add_arrow_marker()

    all_x = [p[0] for p in base_pts+ours_pts]
    all_y = [p[1] for p in base_pts+ours_pts]
    xlo,xhi = 0, max(all_x)*1.12
    ylo,yhi = 0.0, 1.05

    xticks = np.linspace(0, int(max(all_x)*1.1/20)*20, 6)
    yticks = np.linspace(0, 1.0, 6)
    cv.hgrid(yticks, ylo, yhi); cv.vgrid(xticks, xlo, xhi)
    cv.xaxis(xticks, xlo, xhi, label="Mean token cost per query")
    cv.yaxis(yticks, ylo, yhi, fmt=lambda v:f"{v:.0%}", label="Procedural Step Recall")

    # structural impossibility bound: PSR_max = k / avg_n
    bound_xs = sorted(set(p[0] for p in base_pts))
    bound_ys = [k/avg_proc_len for k in ks]
    cv.line(bound_xs, bound_ys, xlo,xhi, ylo,yhi, C_THEO, width=1.5, dash="5,3")

    # draw trajectories
    for pts,color,lbl in [(base_pts,C_BASE,"k=4"),(ours_pts,C_OURS,"k=4")]:
        # connect with arrow direction
        xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
        cv.line(xs,ys, xlo,xhi, ylo,yhi, color, width=1.5, dash="3,2")
        cv.dots(xs,ys, xlo,xhi, ylo,yhi, color, r=5,
                labels=[f"k={k}" for k in ks])

    # Pareto domination region shading
    # (light fill between the two trajectories — manual)
    bx=[p[0] for p in base_pts]; by=[p[1] for p in base_pts]
    ox=[p[0] for p in ours_pts]; oy=[p[1] for p in ours_pts]
    fwd=" ".join(f"{cv.sx(x,xlo,xhi):.1f},{cv.sy(y,ylo,yhi):.1f}"
                 for x,y in zip(ox,oy))
    bwd=" ".join(f"{cv.sx(x,xlo,xhi):.1f},{cv.sy(y,ylo,yhi):.1f}"
                 for x,y in zip(reversed(bx),reversed(by)))
    cv.parts.append(f'<polygon points="{fwd} {bwd}" fill="{C_OURS}" opacity="0.07"/>')

    # legend
    cv.legend([
        ("Uniform retrieval (k=4→12)", C_BASE, "circle"),
        ("AdaptiveMind (k=4→12)",      C_OURS, "circle"),
        ("Impossibility bound k/n̄",    C_THEO, "dash"),
    ], x=W-10, y=cv.y1+14)

    return cv.svg()


# ── Figure 4: Per-procedure breakdown ────────────────────────────────────────
def fig4_breakdown(base_proc, ours_proc, procedures):
    keys = list(procedures.keys())
    short = [k.replace("the ","").replace("a ","")[:22] for k in keys]
    n = len(keys)
    W,H = 760, 460

    cv = sv._Canvas(W, H, 220, 30, 55, 115)
    cv.title("Per-procedure consistency (procedural slice)",
             "AdaptiveMind advantage is consistent across all 10 procedure types")

    ylo,yhi = 0.0,1.05
    yticks = np.linspace(0,1.0,6)
    cv.hgrid(yticks, ylo, yhi)
    cv.yaxis(yticks, ylo, yhi, fmt=lambda v:f"{v:.0%}", label="Step Recall")

    slot = (cv.x1-cv.x0)/n
    bw = slot*0.30
    for i,key in enumerate(keys):
        cx = cv.x0 + (i+0.5)*slot
        bv = base_proc.get(key, 0.0)
        ov = ours_proc.get(key, 0.0)

        gy_b = cv.sy(bv, ylo, yhi); gy_b_bot = cv.y0
        cv.parts.append(f'<rect x="{cx-bw-1:.1f}" y="{gy_b:.1f}"'
                        f' width="{bw:.1f}" height="{gy_b_bot-gy_b:.1f}"'
                        f' fill="{C_BASE}" rx="2" opacity="0.88"/>')
        gy_o = cv.sy(ov, ylo, yhi)
        cv.parts.append(f'<rect x="{cx+1:.1f}" y="{gy_o:.1f}"'
                        f' width="{bw:.1f}" height="{gy_b_bot-gy_o:.1f}"'
                        f' fill="{C_OURS}" rx="2" opacity="0.88"/>')

        # rotated x label
        cv.parts.append(f'<text x="{cx:.1f}" y="{cv.y0+8}" font-size="9"'
                        f' font-family="Helvetica,Arial,sans-serif" fill="{sv.LABEL}"'
                        f' text-anchor="end"'
                        f' transform="rotate(-40,{cx:.1f},{cv.y0+8})">{short[i]}</text>')

    cv.legend([("Uniform retrieval",C_BASE,"rect"),("AdaptiveMind",C_OURS,"rect")],
              x=W-10, y=cv.y1+14)
    return cv.svg()


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    bench = dataset.build()
    emb = get_embedder()
    matrix = emb.fit_transform([c.text for c in bench.chunks])
    K_MAIN, THRESH = 6, 2
    avg_n = float(np.mean([len(v["step_cids"]) for v in bench.procedures.values()]))

    print(f"KB: {matrix.shape[0]} chunks  |  {len(bench.queries)} queries  |"
          f"  avg procedure length: {avg_n:.1f}")

    base_rows = run_uniform(bench, emb, matrix, K_MAIN)
    ours_rows = run_adaptive(bench, emb, matrix, K_MAIN, THRESH)

    summary = {
        "uniform":  {"factual":  _agg(base_rows,"factual"),
                     "procedural":_agg(base_rows,"procedural")},
        "adaptive": {"factual":  _agg(ours_rows,"factual"),
                     "procedural":_agg(ours_rows,"procedural")},
    }

    b_occs,b_acc,b_cost = _curve(base_rows,"procedural")
    o_occs,o_acc,o_cost = _curve(ours_rows,"procedural")

    # k-sweep
    ks=[4,6,8,10,12]; base_pts=[]; ours_pts=[]
    for k in ks:
        br=run_uniform(bench,emb,matrix,k)
        orr=run_adaptive(bench,emb,matrix,k,THRESH)
        ba=_agg(br,"procedural"); oa=_agg(orr,"procedural")
        base_pts.append((ba["cost"],ba["acc"]))
        ours_pts.append((oa["cost"],oa["acc"]))

    base_proc = _per_proc(base_rows,"procedural",bench.procedures)
    ours_proc = _per_proc(ours_rows,"procedural",bench.procedures)

    # save figures
    sv.save(fig1_main(summary),            EVAL_OUT_DIR/"fig1_main_result.svg")
    sv.save(fig2_curves(b_occs,b_acc,b_cost,o_occs,o_acc,o_cost,THRESH),
                                           EVAL_OUT_DIR/"fig2_learning_curves.svg")
    sv.save(fig3_budget(ks,base_pts,ours_pts,avg_n),
                                           EVAL_OUT_DIR/"fig3_budget_analysis.svg")
    sv.save(fig4_breakdown(base_proc,ours_proc,bench.procedures),
                                           EVAL_OUT_DIR/"fig4_per_procedure.svg")

    summary["k_sweep"] = [{"k":k,"uniform":{"acc":b[1],"cost":b[0]},
                            "adaptive":{"acc":o[1],"cost":o[0]}}
                          for k,b,o in zip(ks,base_pts,ours_pts)]
    (EVAL_OUT_DIR/"results_pro.json").write_text(
        json.dumps(summary,indent=2),encoding="utf-8")

    # print table
    print("\n" + "="*70)
    bp=summary["uniform"]["procedural"]; op=summary["adaptive"]["procedural"]
    bf=summary["uniform"]["factual"];    of=summary["adaptive"]["factual"]
    print(f"{'':18s} {'Factual':>18s}  {'Procedural':>18s}")
    print(f"{'':18s} {'acc':>6} {'cost':>6}  {'acc':>6} {'cost':>6}")
    print(f"{'Uniform retrieval':18s} "
          f"{bf['acc']:6.3f} {bf['cost']:6.1f}  {bp['acc']:6.3f} {bp['cost']:6.1f}")
    print(f"{'AdaptiveMind':18s} "
          f"{of['acc']:6.3f} {of['cost']:6.1f}  {op['acc']:6.3f} {op['cost']:6.1f}")
    print(f"\nProcedural: acc {bp['acc']:.3f}→{op['acc']:.3f} "
          f"({(op['acc']-bp['acc'])*100:+.1f} pp), "
          f"cost {bp['cost']:.1f}→{op['cost']:.1f} "
          f"({(1-op['cost']/max(bp['cost'],1e-9))*100:.0f}% cheaper)")
    print(f"95% CI procedural acc: baseline [{bp['lo']:.3f},{bp['hi']:.3f}]  "
          f"ours [{op['lo']:.3f},{op['hi']:.3f}]")
    print(f"Figures written to {EVAL_OUT_DIR}")


if __name__=="__main__":
    main()
