"""mcsrfp CLI — model/dataset tooling for the fingerprint project.

    mcsrfp stats                      dataset + artifact overview
    mcsrfp models                     trained checkpoints (runs/*/best.pt)
    mcsrfp embed <run_id>             embed a run through a checkpoint, show top matches

Uses only pseudonymous ids and manifest files; never prints UUIDs or nicknames.
Supports --json and --no-color like the TCC CLI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[2]
CON = Console()


def _manifest(root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / "data" / "manifest.parquet")


def _out(args, data, render):
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2, default=str))
    else:
        render()


def _table(title: str, cols: list[str]) -> Table:
    t = Table(title=title, title_justify="left", header_style="bold cyan")
    for c in cols:
        t.add_column(c)
    return t


def cmd_stats(root: Path, args) -> int:
    m = _manifest(root)
    data = {"runs": len(m), "players": int(m.player_pseudo_id.nunique()),
            "quality": m.quality_flag.value_counts().to_dict(), "protocols": {}}
    for name in ("grouped", "temporal"):
        d = root / "data" / "protocol" / name
        if d.exists():
            p, r = pd.read_parquet(d / "players.parquet"), pd.read_parquet(d / "runs.parquet")
            data["protocols"][name] = {"folds": int(p.fold.nunique()),
                                       "player_roles": p.role.value_counts().to_dict(),
                                       "run_roles": r.role.value_counts().to_dict()}
    tdir = root / "data" / "tensors"
    data["artifacts"] = {
        "features_v0.parquet": (root / "data/features_v0.parquet").exists(),
        "tensors": {s.name: len(list(s.iterdir())) for s in sorted(tdir.iterdir())}
        if tdir.is_dir() else {}}

    def render():
        CON.print()
        CON.print("[bold cyan]Collection overview[/bold cyan]")
        t = _table("manifest", ["field", "value"])
        t.add_row("runs", str(data["runs"]))
        t.add_row("players", str(data["players"]))
        t.add_row("quality", ", ".join(f"{k} {v}" for k, v in data["quality"].items()))
        CON.print(t)
        for name, pr in data["protocols"].items():
            t = _table(f"protocol/{name}", ["role", "players", "run role", "runs"])
            proles, rroles = pr["player_roles"], pr["run_roles"]
            for i in range(max(len(proles), len(rroles))):
                pl = list(proles.items())
                rr = list(rroles.items())
                t.add_row(pl[i][0] if i < len(pl) else "",
                          str(pl[i][1]) if i < len(pl) else "",
                          rr[i][0] if i < len(rr) else "",
                          str(rr[i][1]) if i < len(rr) else "")
            CON.print(t)
        t = _table("artifacts", ["path", "status"])
        t.add_row("data/features_v0.parquet",
                  "ok" if data["artifacts"]["features_v0.parquet"] else "MISSING")
        for h, n in data["artifacts"]["tensors"].items():
            t.add_row(f"data/tensors/{h}", f"{n} runs")
        CON.print(t)
    _out(args, data, render)
    return 0


def cmd_models(root: Path, args) -> int:
    import torch  # deferred: keeps `stats` fast
    rows = []
    for c in sorted(root.glob("runs/*/best.pt")):
        meta = torch.load(c, map_location="cpu", weights_only=False)
        log = c.parent / "train_log.jsonl"
        n_epochs = sum(1 for _ in open(log)) if log.exists() else None
        rows.append({"dir": c.parent.name, "players": len(meta["players"]),
                     "epoch": meta["epoch"], "epochs": n_epochs,
                     "val_eer": meta["val_eer"], "path": str(c)})

    def render():
        if not rows:
            CON.print("[yellow]no checkpoints under runs/*/best.pt[/yellow]")
            return
        t = _table("trained checkpoints", ["run", "players", "best epoch", "epochs", "val EER"])
        for r in rows:
            t.add_row(r["dir"], str(r["players"]), str(r["epoch"]),
                      str(r["epochs"] or "?"), f"{r['val_eer']:.4f}")
        CON.print(t)
    _out(args, rows, render)
    return 0


def cmd_embed(root: Path, args) -> int:
    import torch
    import torch.nn.functional as Fn
    from .data.dataset import RobustScaler, WindowDataset
    from .data.manifest import manifest_hash
    from .eval.openset import cosine_scores, gallery_centroids
    from .models import m1_small, AAMHead

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, head = m1_small().to(device), AAMHead(64, len(ckpt["players"])).to(device)
    model.load_state_dict(ckpt["model"])
    head.load_state_dict(ckpt["head"])
    model.eval()
    scaler = RobustScaler()
    scaler.median_, scaler.iqr_ = ckpt["scaler_med"], ckpt["scaler_iqr"]

    tensors = root / "data" / "tensors" / manifest_hash(root / "data" / "manifest.parquet")[:12]
    manifest = _manifest(root).set_index("run_id")
    players = pd.read_parquet(root / "data/protocol/grouped/players.parquet")
    runs = pd.read_parquet(root / "data/protocol/grouped/runs.parquet")
    known = set(players[(players.fold == args.fold) & (players.role == "known")].player_pseudo_id)
    rf = runs[runs.fold == args.fold]
    gal_ids = [r for r in rf[rf.role.isin(["train", "val"])].run_id
               if manifest.loc[r, "player_pseudo_id"] in known]
    rows = [{"run_id": r, "player_pseudo_id": manifest.loc[r, "player_pseudo_id"]}
            for r in gal_ids + [args.run]]
    ds_eval = WindowDataset(rows, tensors, mode="eval", seed=0, scaler=scaler)

    def embed(rid):
        if rid not in ds_eval.cache:
            return None
        cont, cat, _ = ds_eval.cache[rid]
        vecs = []
        with torch.no_grad():
            for s in range(0, len(cont) - 1200 + 1, 600):
                X = torch.from_numpy(scaler.transform(cont[s:s + 1200])[None]).float().to(device)
                C = torch.from_numpy(WindowDataset.remap_cat(cat[s:s + 1200])[None]).long().to(device)
                vecs.append(model(X, C))
        return Fn.normalize(torch.cat(vecs).mean(0), dim=0).cpu().numpy()

    cents = gallery_centroids(
        np.stack([e for r in gal_ids if (e := embed(r)) is not None]),
        np.array([manifest.loc[r, "player_pseudo_id"] for r in gal_ids if r in ds_eval.cache]))
    pids, C = np.array(sorted(cents)), np.stack([cents[p] for p in sorted(cents)])
    q = embed(args.run)
    if q is None:
        CON.print(f"[red]run {args.run}: no valid windows (too short or fully masked)[/red]")
        return 1
    s = cosine_scores(q[None], C)[0]
    order = np.argsort(-s)[:args.topk]
    true_p = manifest.loc[args.run, "player_pseudo_id"]
    lab = _labels(root, getattr(args, "hidename", False))
    L = lambda p: lab.get(p, p)  # noqa: E731
    data = {"run": args.run, "player": true_p, "fold": args.fold,
            "matches": [{"player": pids[i], "cosine": float(s[i]),
                         "self": pids[i] == true_p} for i in order]}

    def render():
        t = _table(f"top {args.topk} gallery matches — run {args.run}", ["rank", "player", "cosine"])
        for rank, i in enumerate(order, 1):
            hit = pids[i] == true_p
            name = L(pids[i])
            t.add_row(str(rank), f"[bold green]{name}[/bold green]" if hit else name,
                      f"{s[i]:+.4f}")
        CON.print(t)
        best_pid = pids[order[0]]
        if best_pid == true_p:
            CON.print(f"[bold green]match: {L(true_p)}[/bold green]")
        else:
            CON.print(f"[yellow]best match {L(best_pid)} ({s[order[0]]:+.3f}); "
                      f"true player {L(true_p)} may not be in this fold's gallery[/yellow]")
    _out(args, data, render)
    return 0


def _help() -> int:
    CON.print()
    CON.print("[bold cyan]mcsrfp[/bold cyan] — MCSR Ranked behavioral fingerprinting")
    t = _table("commands", ["command", "description"])
    t.add_row("stats", "dataset, protocols and artifact overview")
    t.add_row("models", "trained checkpoints under runs/*/best.pt")
    t.add_row("embed <run_id> --ckpt <best.pt>", "embed a run; top-k gallery matches")
    t.add_row("similar [player] [--ckpt]", "top-k most similar players (or pairs)")
    t.add_row("compare <a> <b> [--ckpt]", "cosine similarity between two players")
    t.add_row("map [--ckpt]", "2-D player map -> high-res PNG")
    t.add_row("update", "refresh selection/tracks/manifest/protocol/tensors")
    t.add_row("prod-ingest <dir> --ckpt <best.pt>", "single-pass .rrf -> SQLite WAL vector store")
    t.add_row("prod-watch <dir> --ckpt <best.pt>", "24/7 watcher: auto-ingest new .rrf files")
    t.add_row("prod-pairs [--db] [--topk]", "top-k most similar player pairs from SQLite")
    t.add_row("check <file.rrf> --ckpt <best.pt>", "instant suspect .rrf check with verdict")
    t.add_row("prod-reembed <dir> --ckpt <best.pt>", "rebuild fresh SQLite DB for a new checkpoint")
    CON.print(t)
    CON.print("flags: --root PATH   --json   --no-color   --hidename   (-h per command)")
    return 0


def _player_embeddings(root: Path, ckpt: Path) -> pd.DataFrame:
    """Load or build the player-embedding cache for a checkpoint."""
    out = ckpt.parent / "player_embeddings.parquet"
    if not out.exists():
        from .models.embed_cache import build_embeddings
        CON.print("[dim]building embedding cache (one pass over all runs)...[/dim]")
        build_embeddings(ckpt, root / "data" / "manifest.parquet", root / "data" / "tensors")
    return pd.read_parquet(out)


def _labels(root: Path, hide: bool) -> dict[str, str]:
    """pid -> display label: nickname by default, pseudo id with --hidename."""
    if hide:
        return {}
    truth = pd.read_parquet(root / "data/private/truth_table.parquet")
    return dict(zip(truth.player_pseudo_id, truth.nickname))


def _resolve(root: Path, name: str, player_df: pd.DataFrame) -> tuple[str, str]:
    """name -> (pseudo_id, display). Accepts pseudo id (prefix ok) or nickname."""
    truth = pd.read_parquet(root / "data/private/truth_table.parquet")
    truth["nick"] = truth.nickname.str.lower()
    if name.startswith("player_") or len(name) >= 6:
        hit = truth[truth.player_pseudo_id.str.startswith(name)]
        if len(hit) == 1:
            r = hit.iloc[0]
            return r.player_pseudo_id, f"{r.nickname} ({r.player_pseudo_id})"
    hit = truth[truth.nick == name.lower()]
    if len(hit) == 1:
        r = hit.iloc[0]
        return r.player_pseudo_id, f"{r.nickname} ({r.player_pseudo_id})"
    raise SystemExit(f"player '{name}' not found or ambiguous "
                     f"({len(hit)} matches; use the pseudo id)")


def _sim_table(root: Path, ckpt: Path, args, query_pid: str | None) -> int:
    df = _player_embeddings(root, ckpt)
    E = np.stack(df.emb.to_numpy())
    pids = df.player_pseudo_id.to_numpy()
    lab = _labels(root, getattr(args, "hidename", False))
    L = lambda p: lab.get(p, p)  # noqa: E731
    if query_pid is None:  # global pairwise top matches
        S = E @ E.T
        np.fill_diagonal(S, -2)
        i, j = np.unravel_index(np.argsort(-S, axis=None)[:args.topk * 2], S.shape)
        seen, pairs = set(), []
        for a, b in zip(i, j):
            if (b, a) in seen or a == b:
                continue
            seen.add((a, b))
            pairs.append((pids[a], pids[b], S[a, b]))
            if len(pairs) >= args.topk:
                break
        data = pairs

        def render():
            t = _table(f"most similar player pairs", ["player A", "player B", "cosine"])
            for a, b, s in pairs:
                t.add_row(L(a), L(b), f"{s:+.4f}")
            CON.print(t)
        _out(args, data, render)
        return 0
    qi = int(np.flatnonzero(pids == query_pid)[0])
    s = E @ E[qi]
    order = np.argsort(-s)
    order = [i for i in order if i != qi][:args.topk]
    data = {"player": query_pid, "similar": [
        {"player": pids[i], "cosine": float(s[i]), "n_runs": int(df.iloc[i].n_runs)}
        for i in order]}

    def render():
        t = _table(f"most similar to {L(query_pid)}", ["rank", "player", "cosine", "runs"])
        for rank, i in enumerate(order, 1):
            t.add_row(str(rank), L(pids[i]), f"{s[i]:+.4f}", str(int(df.iloc[i].n_runs)))
        CON.print(t)
    _out(args, data, render)
    return 0


def cmd_similar(root: Path, args) -> int:
    ckpt = args.ckpt or _default_ckpt(root)
    if ckpt is None:
        CON.print("[red]no checkpoint found; pass --ckpt[/red]")
        return 1
    pid = _resolve(root, args.player, _player_embeddings(root, ckpt))[0] if args.player else None
    return _sim_table(root, ckpt, args, pid)


def cmd_compare(root: Path, args) -> int:
    ckpt = args.ckpt or _default_ckpt(root)
    if ckpt is None:
        CON.print("[red]no checkpoint found; pass --ckpt[/red]")
        return 1
    df = _player_embeddings(root, ckpt)
    pa, da = _resolve(root, args.a, df)
    pb, db = _resolve(root, args.b, df)
    E = np.stack(df.emb.to_numpy())
    pids = df.player_pseudo_id.to_numpy()
    ia, ib = np.flatnonzero(pids == pa)[0], np.flatnonzero(pids == pb)[0]
    cos = float(E[ia] @ E[ib])
    rank = int(np.flatnonzero(np.argsort(-(E @ E[ia])) == ib)[0]) + 1
    lab = _labels(root, getattr(args, "hidename", False))
    data = {"a": pa, "b": pb, "cosine": cos, "b_rank_in_a": rank, "n_players": len(pids)}

    def render():
        t = _table("player comparison", ["player A", "player B", "cosine", "B's rank vs A", "players"])
        t.add_row(lab.get(pa, pa), lab.get(pb, pb), f"{cos:+.4f}", str(rank), str(len(pids)))
        CON.print(t)
    _out(args, data, render)
    return 0


def _default_ckpt(root: Path) -> Path | None:
    cks = list(root.glob("runs/*/best.pt"))
    return max(cks, key=lambda p: p.stat().st_mtime) if cks else None


def cmd_map(root: Path, args) -> int:
    """2-D player map: reduce the checkpoint's player embeddings with t-SNE (or
    PCA) and render a high-res PNG labeled with nicknames."""
    ckpt = args.ckpt or _default_ckpt(root)
    if ckpt is None:
        CON.print("[red]no checkpoint found; pass --ckpt[/red]")
        return 1
    df = _player_embeddings(root, ckpt)
    E = np.stack(df.emb.to_numpy())
    pids = df.player_pseudo_id.to_numpy()
    if args.method == "pca":
        from sklearn.decomposition import PCA
        xy = PCA(n_components=2, random_state=args.seed).fit_transform(E)
    else:
        from sklearn.manifold import TSNE
        perp = min(30, len(E) - 1)
        xy = TSNE(n_components=2, perplexity=perp, init="pca",
                  learning_rate="auto", random_state=args.seed).fit_transform(E)

    roles = {}
    pp = root / "data" / "protocol" / "grouped" / "players.parquet"
    if pp.exists():
        p = pd.read_parquet(pp)
        roles = dict(zip(p[p.fold == args.fold].player_pseudo_id,
                         p[p.fold == args.fold].role))
    lab = _labels(root, getattr(args, "hidename", False))
    colors = {"known": "#2b7fff", "val_unknown": "#f5a623",
              "test_unknown": "#e5484d", "casual": "#8a8f98"}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(24, 16), dpi=200)
    for role in ("casual", "val_unknown", "test_unknown", "known"):
        idx = [i for i, p in enumerate(pids) if roles.get(p) == role]
        if not idx:
            continue
        ax.scatter(xy[idx, 0], xy[idx, 1], s=14 if role == "casual" else 34,
                   c=colors[role], label=f"{role} ({len(idx)})",
                   alpha=0.55 if role == "casual" else 0.9,
                   edgecolors="none", zorder=2 if role == "casual" else 3)
    unroled = [i for i, p in enumerate(pids) if p not in roles]
    if unroled:
        ax.scatter(xy[unroled, 0], xy[unroled, 1], s=14, c=colors["casual"],
                   alpha=0.55, edgecolors="none", label=f"other ({len(unroled)})")
    lab_idx = list(range(len(pids))) if args.all_labels else [
        i for i, p in enumerate(pids) if int(df.iloc[i].n_runs) >= 20]
    for i in lab_idx:
        ax.annotate(lab.get(pids[i], pids[i]), xy[i],
                    xytext=(3, 3), textcoords="offset points",
                    fontsize=4.5, color="#dddddd", alpha=0.85)
    ax.legend(markerscale=2, fontsize=10)
    ax.set_title(f"player embedding map — {ckpt.parent.name} "
                 f"({args.method}, seed {args.seed})", fontsize=14)
    ax.set_xticks([]), ax.set_yticks([])
    fig.set_facecolor("#111418"), ax.set_facecolor("#111418")
    fig.tight_layout()
    out = args.out or ckpt.parent / f"player_map_{args.method}.png"
    fig.savefig(out)
    CON.print(f"[green]map saved:[/green] {out}  "
              f"({len(pids)} players, {len(lab_idx)} labeled)")
    return 0


def cmd_update(root: Path, args) -> int:
    """Refresh everything after new replays are ingested (selection -> tracks ->
    manifest -> protocol -> tensors). Incremental: track building skips files
    already built. Stale embedding caches under runs/*/ are removed so they
    rebuild on next `similar`/`embed` call."""
    import subprocess
    py = sys.executable
    steps = []
    # 1. selection (exclusive-create outputs -> clear intentionally for refresh)
    for rel in ("data/all_files.txt", "data/all_selection.json",
                "data/private/all_selection.json"):
        (root / rel).unlink(missing_ok=True)
    steps.append(["00_select_smoke.py", "--config", "configs/full.yaml"])
    steps.append(["01_build_tracks.py", "--files-from", "data/all_files.txt",
                  "--out", "data/tracks", "--workers", str(args.workers), "--tcc", "../TCC", "--fast"])
    steps.append(["02_build_manifest.py", "--overwrite"])
    steps.append(["03_make_protocol.py", "--overwrite"])
    steps.append(["06_build_tensors.py"])
    for s in steps:
        CON.print(f"[cyan]> python scripts/{s[0]}[/cyan]")
        r = subprocess.run([py, str(root / "scripts" / s[0]), *s[1:]], cwd=root)
        if r.returncode != 0:
            CON.print(f"[red]{s[0]} failed (exit {r.returncode})[/red]")
            return r.returncode
    removed = 0
    for p in root.glob("runs/*/*embeddings.parquet"):
        p.unlink()
        removed += 1
    CON.print(f"[green]update complete; cleared {removed} stale embedding caches[/green]")
    return 0


def _read_salt(root: Path) -> str | None:
    p = root / "data" / "private" / "salt.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def _load_prod_cfg(root: Path, cfg_path: Path | None) -> dict:
    import yaml
    p = cfg_path if cfg_path else (root / "configs" / "prod.yaml")
    if p and p.exists():
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {}


def _resolve_prod_args(root: Path, args) -> dict:
    cfg = _load_prod_cfg(root, getattr(args, "config", None))
    flt = cfg.get("filters") or {}
    ckpt_raw = getattr(args, "ckpt", None) or cfg.get("ckpt")
    if not ckpt_raw:
        raise SystemExit("Provide --ckpt or set `ckpt:` in configs/prod.yaml")
    ckpt = Path(ckpt_raw)
    if not ckpt.is_absolute():
        ckpt = root / ckpt
    folder_raw = getattr(args, "folder", None) or cfg.get("replays_dir")
    folder = Path(folder_raw) if folder_raw else None
    if folder and not folder.is_absolute():
        folder = root / folder
    db_raw = getattr(args, "db", None) or cfg.get("db") or "data/prod.sqlite3"
    db_path = Path(db_raw)
    if not db_path.is_absolute():
        db_path = root / db_path
    backup_raw = getattr(args, "backup", None) or cfg.get("backup")
    backup = Path(backup_raw) if backup_raw else None
    return {
        "ckpt": ckpt,
        "folder": folder,
        "db": db_path,
        "backup": backup,
        "max_runs": getattr(args, "max_runs", None) or int(cfg.get("max_runs_per_player", 60)),
        "batch_size": getattr(args, "batch_size", None) or int(cfg.get("batch_size", 25)),
        "interval": getattr(args, "interval", None) or int(cfg.get("watch_interval_sec", 60)),
        "thr_1pct": float(cfg.get("thr_1pct", 0.747)),
        "thr_01pct": float(cfg.get("thr_01pct", 0.820)),
        "min_match_elo": int(flt.get("min_match_elo", 0)),
        "min_meta_version": int(flt.get("min_meta_version", 0)),
        "max_files": getattr(args, "limit", None) if getattr(args, "limit", None) is not None else int(flt.get("max_files", 0)),
    }


def cmd_prod_ingest(root: Path, args) -> int:
    from .prod import EmbeddingStore, LiveEmbedder

    p = _resolve_prod_args(root, args)
    embedder = LiveEmbedder(p["ckpt"])
    store = EmbeddingStore(
        p["db"], max_runs_per_player=p["max_runs"], model_id=embedder.model_id,
        thr_1pct=p["thr_1pct"], thr_01pct=p["thr_01pct"],
    )
    try:
        res = embedder.ingest_folder(
            p["folder"], store, salt=_read_salt(root),
            batch_size=p["batch_size"], backup_to=p["backup"],
            min_match_elo=p["min_match_elo"], min_meta_version=p["min_meta_version"],
            max_files=p["max_files"], verbose=not getattr(args, "json", False),
        )
        data = {**res, "store": store.stats(), "db": str(p["db"])}
    finally:
        store.close()
    _out(args, data, lambda: CON.print(
        f"[bold green]ingested[/bold green] files_ok={data['files_ok']} skipped={data['files_skipped']} "
        f"runs={data['runs_embedded']} (min_elo={p['min_match_elo']}) | store={data['store']['n_players']} players, "
        f"{data['store']['n_runs']} runs ({data['store']['size_mb']} MB) -> {p['db']}"
    ))
    return 0


def cmd_prod_reembed(root: Path, args) -> int:
    p = _resolve_prod_args(root, args)
    if p["db"].exists():
        p["db"].unlink()
    return cmd_prod_ingest(root, args)


def cmd_prod_watch(root: Path, args) -> int:
    import time
    from datetime import datetime
    from .prod import EmbeddingStore, LiveEmbedder

    p = _resolve_prod_args(root, args)
    embedder = LiveEmbedder(p["ckpt"])
    store = EmbeddingStore(
        p["db"], max_runs_per_player=p["max_runs"], model_id=embedder.model_id,
        thr_1pct=p["thr_1pct"], thr_01pct=p["thr_01pct"],
    )
    salt = _read_salt(root)
    CON.print(
        f"[bold cyan]prod-watch[/bold cyan] folder={p['folder']} | ckpt={embedder.model_id} "
        f"| db={p['db']} | min_elo={p['min_match_elo']} | interval={p['interval']}s (Ctrl+C to stop)"
    )
    try:
        while True:
            res = embedder.ingest_folder(
                p["folder"], store, salt=salt,
                batch_size=p["batch_size"], backup_to=p["backup"],
                min_match_elo=p["min_match_elo"], min_meta_version=p["min_meta_version"],
                max_files=p["max_files"], verbose=True,
            )
            if res["files_ok"] > 0 or res["files_skipped"] > 0:
                st = store.stats()
                ts = datetime.now().strftime("%H:%M:%S")
                CON.print(
                    f"[{ts}] +{res['files_ok']} files ({res['runs_embedded']} runs, "
                    f"{res['files_skipped']} skipped) -> {st['n_players']} players, "
                    f"{st['n_runs']} runs ({st['size_mb']} MB)"
                )
            time.sleep(p["interval"])
    except KeyboardInterrupt:
        CON.print("\n[yellow]prod-watch stopped cleanly.[/yellow]")
    finally:
        store.close()
    return 0


def cmd_prod_pairs(root: Path, args) -> int:
    from .prod import EmbeddingStore

    db_path = args.db or (root / "data" / "prod.sqlite3")
    if not db_path.exists():
        raise SystemExit(f"Missing SQLite store {db_path}. Run `mcsrfp prod-ingest` first.")
    store = EmbeddingStore(db_path)
    try:
        pairs = store.top_similar_pairs(top_k=args.topk)
        st = store.stats()
    finally:
        store.close()
    lab = _labels(root, getattr(args, "hidename", False))
    L = lambda p: lab.get(p, p)  # noqa: E731

    def render():
        CON.print(f"[dim]store: {st['n_players']} players, {st['n_runs']} runs ({st['size_mb']} MB)[/dim]")
        t = _table(f"top-{len(pairs)} most similar player pairs", ["rank", "player A", "player B", "cosine", "verdict"])
        for i, r in enumerate(pairs, 1):
            t.add_row(str(i), L(r["player_a"]), L(r["player_b"]), f"{r['cosine']:+.4f}", r["verdict"])
        CON.print(t)

    _out(args, pairs, render)
    return 0


def cmd_check(root: Path, args) -> int:
    from .prod import EmbeddingStore, LiveEmbedder

    p = _resolve_prod_args(root, args)
    if not p["db"].exists():
        raise SystemExit(f"Missing SQLite store {p['db']}. Run `mcsrfp prod-ingest` first.")
    embedder = LiveEmbedder(p["ckpt"])
    store = EmbeddingStore(p["db"], thr_1pct=p["thr_1pct"], thr_01pct=p["thr_01pct"])
    try:
        results = embedder.check_rrf(args.rrf_file, store, top_k=args.topk)
    finally:
        store.close()
    lab = _labels(root, getattr(args, "hidename", False))
    L = lambda p: lab.get(p, p)  # noqa: E731

    def render():
        for r in results:
            CON.print(f"\n[bold cyan]Suspect:[/bold cyan] {r['nickname'] or r['run_id']} ({r['n_windows']} windows)")
            t = _table("top matches", ["rank", "player", "cosine", "bin", "verdict"])
            for idx, m in enumerate(r["matches"], 1):
                t.add_row(str(idx), L(m["player_id"]), f"{m['cosine']:+.4f}", m["matched_bin"], m["verdict"])
            CON.print(t)

    _out(args, results, render)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="mcsrfp")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-color", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for p in (sub.add_parser("stats"), sub.add_parser("models")):
        p.add_argument("--json", action="store_true")
        p.add_argument("--no-color", action="store_true")
    e = sub.add_parser("embed")
    e.add_argument("--json", action="store_true")
    e.add_argument("--no-color", action="store_true")
    e.add_argument("--hidename", action="store_true")
    e.add_argument("run")
    e.add_argument("--ckpt", type=Path, required=True)
    e.add_argument("--fold", type=int, default=0)
    e.add_argument("--topk", type=int, default=5)
    s = sub.add_parser("similar")
    s.add_argument("--json", action="store_true")
    s.add_argument("--no-color", action="store_true")
    s.add_argument("--hidename", action="store_true")
    s.add_argument("player", nargs="?", default=None)
    s.add_argument("--ckpt", type=Path, default=None)
    s.add_argument("--topk", type=int, default=10)
    c = sub.add_parser("compare")
    c.add_argument("--json", action="store_true")
    c.add_argument("--no-color", action="store_true")
    c.add_argument("--hidename", action="store_true")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--ckpt", type=Path, default=None)
    mp = sub.add_parser("map")
    mp.add_argument("--json", action="store_true")
    mp.add_argument("--no-color", action="store_true")
    mp.add_argument("--hidename", action="store_true")
    mp.add_argument("--ckpt", type=Path, default=None)
    mp.add_argument("--method", choices=["tsne", "pca"], default="tsne")
    mp.add_argument("--fold", type=int, default=0)
    mp.add_argument("--seed", type=int, default=42)
    mp.add_argument("--all-labels", action="store_true")
    mp.add_argument("--out", type=Path, default=None)
    u = sub.add_parser("update")
    u.add_argument("--json", action="store_true")
    u.add_argument("--no-color", action="store_true")
    u.add_argument("--workers", type=int, default=4)

    pi = sub.add_parser("prod-ingest")
    pi.add_argument("folder", type=Path, nargs="?", default=None)
    pi.add_argument("--config", type=Path, default=None)
    pi.add_argument("--ckpt", type=Path, default=None)
    pi.add_argument("--db", type=Path, default=None)
    pi.add_argument("--max-runs", type=int, default=None)
    pi.add_argument("--batch-size", type=int, default=None)
    pi.add_argument("--limit", type=int, default=None, help="max newest .rrf files to ingest (0 = all)")
    pi.add_argument("--backup", type=Path, default=None)
    pi.add_argument("--json", action="store_true")
    pi.add_argument("--no-color", action="store_true")

    ck = sub.add_parser("check")
    ck.add_argument("rrf_file", type=Path)
    ck.add_argument("--config", type=Path, default=None)
    ck.add_argument("--ckpt", type=Path, default=None)
    ck.add_argument("--db", type=Path, default=None)
    ck.add_argument("--topk", type=int, default=5)
    ck.add_argument("--hidename", action="store_true")
    ck.add_argument("--json", action="store_true")
    ck.add_argument("--no-color", action="store_true")

    re_ = sub.add_parser("prod-reembed")
    re_.add_argument("folder", type=Path, nargs="?", default=None)
    re_.add_argument("--config", type=Path, default=None)
    re_.add_argument("--ckpt", type=Path, default=None)
    re_.add_argument("--db", type=Path, default=None)
    re_.add_argument("--max-runs", type=int, default=None)
    re_.add_argument("--batch-size", type=int, default=None)
    re_.add_argument("--backup", type=Path, default=None)
    re_.add_argument("--json", action="store_true")
    re_.add_argument("--no-color", action="store_true")

    pw = sub.add_parser("prod-watch")
    pw.add_argument("folder", type=Path, nargs="?", default=None)
    pw.add_argument("--config", type=Path, default=None)
    pw.add_argument("--ckpt", type=Path, default=None)
    pw.add_argument("--db", type=Path, default=None)
    pw.add_argument("--interval", type=int, default=None)
    pw.add_argument("--max-runs", type=int, default=None)
    pw.add_argument("--batch-size", type=int, default=None)
    pw.add_argument("--backup", type=Path, default=None)
    pw.add_argument("--no-color", action="store_true")

    pp = sub.add_parser("prod-pairs")
    pp.add_argument("--db", type=Path, default=None)
    pp.add_argument("--topk", type=int, default=20)
    pp.add_argument("--hidename", action="store_true")
    pp.add_argument("--json", action="store_true")
    pp.add_argument("--no-color", action="store_true")

    args = ap.parse_args()
    global CON
    CON = Console(no_color=args.no_color)
    if args.cmd is None:
        return _help()
    root = args.root.resolve()
    return {"stats": cmd_stats, "models": cmd_models, "embed": cmd_embed,
            "similar": cmd_similar, "compare": cmd_compare, "map": cmd_map,
            "update": cmd_update, "prod-ingest": cmd_prod_ingest,
            "prod-watch": cmd_prod_watch, "prod-pairs": cmd_prod_pairs,
            "check": cmd_check, "prod-reembed": cmd_prod_reembed}[args.cmd](root, args)


if __name__ == "__main__":
    sys.exit(main())
