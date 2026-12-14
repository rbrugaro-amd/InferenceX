"""commit_stack.py <tree> <final_dir>: build the r2d-k2 commit stack in <tree> (branch at b1d00719d, clean) from the final
files in <final_dir>: commit k = final with options after k stripped. Prints each commit's files; py_compiles them."""
import os
import py_compile
import re
import subprocess
import sys

tree, final = sys.argv[1], sys.argv[2]
FILES = [
    "atom/models/kimi_k3/mono/build_plan.py", "atom/models/kimi_k3/mono/kernels/layer.py",
    "atom/models/kimi_k3/mono/kernels/stages/moe.py", "atom/models/kimi_k3/mono/runner.py", "atom/mono/device/gemv.py",
    "atom/mono/plan/build_key.py", "atom/utils/envs.py", "docs/environment_variables.md",
    "atom/models/kimi_k3/mono/route_stats.py", "tests/models/test_kimi_k3_mono_k2_options_twin.py",
    "tests/models/test_kimi_k3_mono_route_stats.py",
]
NEW = {"atom/models/kimi_k3/mono/route_stats.py", "tests/models/test_kimi_k3_mono_k2_options_twin.py",
       "tests/models/test_kimi_k3_mono_route_stats.py"}


def git(*a):
    return subprocess.run(["git", "-C", tree, *a], check=True, capture_output=True, text=True).stdout


def head(f):
    return git("show", f"b1d00719d:{f}")


def block_span(s, name):
    """(start, end) of top-level function ``name`` with its decorators, to the next top-level statement."""
    m = re.search(rf"^(@traced\n)?def {name}\(", s, re.M)
    assert m, name
    start = m.start()
    nxt = re.search(r"^(?=@|def |class |[A-Z_][A-Z0-9_]* = |# -{10})", s[m.end():], re.M)
    end = m.end() + nxt.start() if nxt else len(s)
    return start, end


def revert_fn(s, h, name):
    a, b = block_span(s, name)
    c, d = block_span(h, name)
    return s[:a] + h[c:d] + s[b:]


def drop_fn(s, name):
    a, b = block_span(s, name)
    return s[:a] + s[b:]


def drop(s, text):
    assert text in s, text[:100]
    return s.replace(text, "", 1)


def env_drop(s, var):
    i = s.index(f'"{var}"')
    k = s.rfind("\n", 0, i)
    while True:
        prev = s.rfind("\n", 0, k)
        if s[prev + 1:k].strip().startswith("#"):
            k = prev
        else:
            break
    m = re.search(r'\n(    == "1",|    \),|[^\n]*"\),)\n', s[i:])
    if s[i:].split("\n", 1)[0].rstrip().endswith(","):  # one-line entry
        end = i + len(s[i:].split("\n", 1)[0])
    else:
        end = i + m.end() - 1
    return s[:k] + s[end:]


def doc_drop(s, var):
    return "\n".join(l for l in s.split("\n") if not l.startswith(f"| **{var}**"))


def cases_drop(s, opt):
    return "\n".join(l for l in s.split("\n") if not (l.strip().startswith("(") and f'"{opt}"' in l))


M = "atom/models/kimi_k3/mono/kernels/stages/moe.py"
L = "atom/models/kimi_k3/mono/kernels/layer.py"
B = "atom/models/kimi_k3/mono/build_plan.py"
E = "atom/utils/envs.py"
D = "docs/environment_variables.md"
T = "tests/models/test_kimi_k3_mono_k2_options_twin.py"


def field_drop(s, name):
    """A K2Build field and its comment lines, and its c-dict entry."""
    m = re.search(rf"^    {name}: [^\n]*\n", s, re.M)
    a = m.start()
    while True:
        prev = s.rfind("\n", 0, a - 1)
        if s[prev + 1:a].strip().startswith("#"):
            a = prev + 1
        else:
            break
    s = s[:a] + s[m.end():]
    return s.replace(f'            "{name}": key.{name},\n', "", 1)


def strip_option(fs, opt):
    if opt == "up_wide":
        fs[M] = revert_fn(fs[M], head(M), "run_up")
        for fn in ("stage_up2", "up_epilogue", "up_rows"):
            fs[M] = drop_fn(fs[M], fn)
        fs[M] = drop(fs[M], "    close_dma_group,\n")
        var = "ATOM_K3_MONO_K2_UP_WIDE"
    elif opt == "mixed_tile":
        h = head(M)
        fs[M] = drop(fs[M], "# a dead lane's peer-load word index: past any resource's bound\nOOB_WORD = 0x3FFFFFF0\n\n\n")
        fs[M] = revert_fn(fs[M], h, "latq_peer_words")
        fs[M] = revert_fn(fs[M], h, "stage_ug")
        a, b = block_span(fs[M], "ug_b_operand")
        fs[M] = fs[M][:a] + UBO_PB + fs[M][b:]
        for old_, new_ in UGT_MIXED:
            assert old_ in fs[M], old_[:60]
            fs[M] = fs[M].replace(old_, new_, 1)
        var = "ATOM_K3_MONO_K2_MIXED_TILE"
    elif opt == "early_batch":
        fs[M] = revert_fn(fs[M], head(M), "early_compute")
        for fn in ("early_out_groups", "latent_quant_push"):
            fs[M] = drop_fn(fs[M], fn)
        var = "ATOM_K3_MONO_K2_EARLY_BATCH"
    elif opt == "early_bufs":
        fs[M] = revert_fn(fs[M], head(M), "early_units")
        fs[M] = drop_fn(fs[M], "staged_copies_deep")
        fs[M] = drop(fs[M], "    ring_publish,\n")
        fs["atom/mono/device/gemv.py"] = head("atom/mono/device/gemv.py")
        fs[L] = drop(fs[L], '            "xl_words": xl_words,\n')
        var = "ATOM_K3_MONO_K2_EARLY_BUFS"
    elif opt == "latq_batch":
        fs[M] = revert_fn(fs[M], head(M), "load_latq")
        var = "ATOM_K3_MONO_K2_LATQ_BATCH"
    elif opt == "ug_early":
        fs[M] = revert_fn(fs[M], head(M), "run_ug")
        fs[M] = drop_fn(fs[M], "ug_first")
        fs[L] = fs[L].replace(
            "        # a Python choice, not a traced ``if`` (whose bound names stay inside)\n"
            "        first = k2b.ug_first(c, bid, nu) if key.ug_early else None\n"
            "        k2b.load_latq(c)\n", "        k2b.load_latq(c)\n")
        fs[L] = fs[L].replace("        k2b.run_ug(c, bid, nu, first)\n", "        k2b.run_ug(c, bid, nu)\n")
        var = "ATOM_K3_MONO_K2_UG_EARLY"
    elif opt == "peer_batch":
        # the options plumbing goes with the first option
        fs[M] = revert_fn(fs[M], head(M), "ug_tile")
        fs[M] = drop_fn(fs[M], "ug_b_operand")
        fs[L] = head(L)
        fs[B] = head(B)
        fs["atom/mono/plan/build_key.py"] = head("atom/mono/plan/build_key.py")
        fs[T] = None
        fs[E] = env_drop(fs[E], "ATOM_K3_MONO_K2_PEER_BATCH")
        fs[D] = doc_drop(fs[D], "ATOM_K3_MONO_K2_PEER_BATCH")
        return
    elif opt == "route_stats":
        for f in ("atom/models/kimi_k3/mono/route_stats.py", "tests/models/test_kimi_k3_mono_route_stats.py"):
            fs[f] = None
        fs["atom/models/kimi_k3/mono/runner.py"] = head("atom/models/kimi_k3/mono/runner.py")
        for v in ("ATOM_K3_MONO_ROUTE_STATS_EVERY", "ATOM_K3_MONO_ROUTE_STATS"):
            fs[E] = env_drop(fs[E], v)
            fs[D] = doc_drop(fs[D], v)
        return
    else:
        raise ValueError(opt)
    if opt != "peer_batch":
        fs[L] = field_drop(fs[L], opt)
        fs[B] = drop(fs[B], f'        "{opt}": envs.{var},\n')
        fs[E] = env_drop(fs[E], var)
        fs[D] = doc_drop(fs[D], var)
        if fs.get(T):
            fs[T] = cases_drop(fs[T], opt)


UBO_PB = '''def ug_b_operand(c, i, st, t, kb, ahead, depth, peer):
    """``ug_tile``'s B operand of K step ``st`` (the i-th of the wave's) for
    this lane's pick of token t: from LDS, or the peer buffer (``peer``;
    loaded ahead, ``ahead[i]``, at a ``peer_batch`` depth)."""
    if depth > 0:
        return ahead[i]
    if peer:
        return latq_peer_words(c, t, st, kb)
    return fx.Vector(
        fx.ptr_load(
            c["latq"] + (t * (LAT // 8) + st * 16 + kb * 4),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )


'''
UGT_MIXED = [
    ('''def ug_tile(c, task, ops, first, count, peer=False, mixed=False):
    """``stage_ug``'s pass over the picks at first .. first + min(count, 16)
    (pick order, ``load_route``): a pick an MFMA column, its token's latent row
    from LDS (``peer``: from the peer buffer, ``latq_peer_words``, for rows
    past ``LDS_LATENT_ROWS``; ``mixed``: each column from where its row is,
    a lane past the LDS rows from the peer buffer, the others from LDS); the
    epilogue writes each pick's INTER row. A column's sums are its own, so
    which tile a pick lands in leaves its bits alone."""''', '''def ug_tile(c, task, ops, first, count, peer=False):
    """``stage_ug``'s pass over the picks at first .. first + min(count, 16)
    (pick order, ``load_route``): a pick an MFMA column, its token's latent row
    from LDS (``peer``: from the peer buffer, ``latq_peer_words``, for rows
    past ``LDS_LATENT_ROWS``); the epilogue writes each pick's INTER row."""'''),
    ('''    lq = lds_latent_rows(c["S"])
    # Python choices, not traced ``if``s: a name an ``if``'s branches bind is
    # not seen past it. ``mixed``: whether this lane's row is in the peer
    # buffer, and its LDS row (clamped; unused where it is not)
    far = (t >= fx.Int32(lq)) if mixed else None
    tl = fx.min(t, fx.Int32(lq - 1)) if mixed else t
''', ""),
    ("depth = min(c.get(\"peer_batch\", 0), len(steps)) if (peer or mixed) else 0",
     "depth = min(c.get(\"peer_batch\", 0), len(steps)) if peer else 0"),
    ("ahead = [latq_peer_words(c, t, steps[j], kb, far) for j in range(depth)]",
     "ahead = [latq_peer_words(c, t, steps[j], kb) for j in range(depth)]"),
    ("bw = ug_b_operand(c, i, st, t, tl, kb, far, ahead, depth, peer, mixed)",
     "bw = ug_b_operand(c, i, st, t, kb, ahead, depth, peer)"),
    ("ahead.append(latq_peer_words(c, t, steps[i + depth], kb, far))",
     "ahead.append(latq_peer_words(c, t, steps[i + depth], kb))"),
]
ORDER = ["route_stats", "peer_batch", "mixed_tile", "ug_early", "latq_batch", "early_bufs", "up_wide"]
MSG = {
    "route_stats": "feat(k3-mono): ATOM_K3_MONO_ROUTE_STATS, the distinct routed experts a K2 launch touches (diagnostic)",
    "peer_batch": "feat(k3-mono): K2 build options from ATOM_K3_MONO_K2_* switches; peer-buffer latent loads in flight ahead (PEER_BATCH)",
    "ug_early": "feat(k3-mono): K2 issues its first ug task's expert weights before the latent gather (UG_EARLY)",
    "latq_batch": "feat(k3-mono): K2 polls the latent gather's passes in batches, ROCm/ATOM#3895's LATQ_BATCH (LATQ_BATCH)",
    "early_bufs": "feat(k3-mono): K2's early GEMVs keep more x staging copies in flight (EARLY_BUFS)",
    "mixed_tile": "feat(k3-mono): K2 at 65-80 rows runs one mixed ug tile for LDS and peer-buffer latent rows (MIXED_TILE)",
    "up_wide": "feat(k3-mono): K2 runs a fifth token group's up-projection beside the other four (UP_WIDE)",
}
keep = sys.argv[3].split(",") if len(sys.argv) > 3 else ORDER
order = [o for o in ORDER if o in keep]
final_fs = {f: open(os.path.join(final, f)).read() if os.path.exists(os.path.join(final, f)) else None for f in FILES}
for k, opt in enumerate(order):
    if k >= int(os.environ.get("STOP_AFTER", "99")):
        break
    fs = dict(final_fs)
    for later in reversed(order[k + 1:]):
        strip_option(fs, later)
    for f, s in fs.items():
        p = os.path.join(tree, f)
        if s is None:
            if os.path.exists(p):
                os.remove(p)
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(s)
        if f.endswith(".py"):
            py_compile.compile(p, doraise=True)
    git("add", "-A")
    print(opt, git("diff", "--cached", "--stat").strip().splitlines()[-1])
    if os.environ.get("DRY") == "1":
        if k + 1 < int(os.environ.get("STOP_AFTER", "99")):
            git("reset", "-q")
        continue
    body = open(os.path.join(final, f"msg_{opt}.txt")).read() if os.path.exists(os.path.join(final, f"msg_{opt}.txt")) else ""
    subprocess.run(["git", "-C", tree, "-c", "gc.auto=0", "commit", "-q", "-m", MSG[opt] + ("\n\n" + body if body else "")],
                   check=True)
