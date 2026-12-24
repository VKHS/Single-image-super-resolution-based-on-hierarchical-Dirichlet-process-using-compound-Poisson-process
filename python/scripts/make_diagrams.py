"""Block diagrams of the method (Graphviz): docs/diagrams/*.dot -> .png and .svg.

    python python/scripts/make_diagrams.py                   # every diagram
    python python/scripts/make_diagrams.py poisson_family    # one diagram

The graphical model of the HDP-CPP (docs/diagrams/hdpcpp_graphical_model.png) is drawn by
make_figures.py.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "diagrams"

FONT = 'fontname="Helvetica"'
BLUE = "#2b6cb0"
RED = "#c53030"
GREY = "#4a5568"

DIAGRAMS = {}

DIAGRAMS["pipeline_overview"] = f"""
digraph G {{
  graph [rankdir=TB, {FONT}, fontsize=12, nodesep=0.35, ranksep=0.32, bgcolor="white", pad=0.25];
  node  [shape=box, style="rounded,filled", fillcolor="#f7fafc", color="{GREY}", {FONT}, fontsize=11];
  edge  [color="{GREY}", arrowsize=0.7, {FONT}, fontsize=9];

  subgraph cluster_begin {{
    label="BEGINNING STAGE"; style="rounded"; color="{GREY}"; fontsize=12;
    b1 [label="Daub-8 magnitude in the frequency domain\\n16-point grid, DC at position 9 (x2);\\nwarped to pi/s for s != 2"];
    b2 [label="two-state seed, Eq. (2)\\nN_BLUE(9, 8) vs N_RED(9, 21)\\nblue: |q - 9| <= 3, red: otherwise", fillcolor="#ebf4ff"];
    b1 -> b2;
  }}

  subgraph cluster_train {{
    label="TRAINING STAGE (sequential over the image bank, J = 28 LR-HR pairs)"; style="rounded"; color="{GREY}";
    t1 [label="LR-HR pair j\\n(ideal LPF at pi/s + decimation, or bicubic)"];
    t2 [label="highest-PSNR coefficients of pair j\\nLevenberg-Marquardt on  Y ~ A_h^T (s X) A_h\\nLaplace precision of every coefficient"];
    t3 [label="CPP sequence: free frequency bins\\n(DC = sqrt(s) and alias zeros fixed)"];
    t4 [label="blocked Gibbs sampling of the HDP-CPP\\n8000 sweeps: segmentation | (mu, sigma) | lambda | (alpha, gamma), G", fillcolor="#fff5f5"];
    t5 [label="posterior mean coefficients\\n-> symmetrising -> start of pair j + 1"];
    t6 [label="inter-scale HDP: mixture of Gaussian operators\\nshared by the relations 2->1 (inside LR) and 1->0 (LR->HR)", fillcolor="#f0fff4"];
    t1 -> t2 -> t3 -> t4 -> t5;
    t5 -> t1 [style=dashed, label="  next pair", constraint=false];
    t5 -> t6 [label="  after the last pair"];
  }}

  subgraph cluster_end {{
    label="END STAGE (up-scaling an LR image X)"; style="rounded"; color="{GREY}";
    e1 [label="LL path: A_h^T (s X) A_h\\n(LR image = level-0 LL sub-band)"];
    e2 [label="two-level decomposition of X\\nlevel-0 sub-bands from the operators (1->0)"];
    e3 [label="self-validation: same operators on 2->1\\nrho_b = clip(<P, T> / <P, P>, 0, 1)"];
    e4 [label="inverse 2D-DWT\\nY = WZP + sum_b S_b(rho_b W_b)"];
    e5 [label="optional: compound-Poisson denoising (before),\\nGaussian post-filter (after)", fillcolor="#fffff0"];
    e2 -> e3 -> e4; e1 -> e4; e4 -> e5;
  }}
  b2 -> t1;
  t6 -> e2;
}}
"""

DIAGRAMS["blocked_gibbs_sweep"] = f"""
digraph G {{
  graph [rankdir=LR, {FONT}, fontsize=11, nodesep=0.3, ranksep=0.35, pad=0.25];
  node [shape=box, style="rounded,filled", fillcolor="#f7fafc", color="{GREY}", {FONT}, fontsize=10];
  edge [color="{GREY}", arrowsize=0.6];
  s1 [label="1  segmentation (blocked)\\nbackward messages B*, B of the\\nexplicit-duration model; forward\\nsampling of states and lengths", fillcolor="#fff5f5"];
  s2 [label="2  mixture parameters\\n(mu_k, sigma2_k) | segments\\nNIG posterior, precision-weighted"];
  s3 [label="3  CPP rates\\nlambda_k ~ Gamma(a + sum(d - 1), b + n_k)\\n(censored last segment completed)"];
  s4 [label="4  auxiliary tables | path, alpha, beta\\nw_j ~ Beta(alpha (1 - beta_j), n_j)\\nm_jj ~ Poisson(-alpha beta_j log w_j)\\nm_jk ~ CRT(n_jk, alpha beta_k)"];
  s5 [label="5  concentrations and group measures G\\ngamma, beta, alpha | tables;\\nthen pi_0, pi_j | alpha, beta, path"];
  acc [label="after burn-in: accumulate\\nmu_z(t), boundaries, co-assignment", shape=note];
  s1 -> s2 -> s3 -> s4 -> s5;
  s5 -> s1 [label=" next sweep", constraint=false];
  s5 -> acc [style=dashed];
}}
"""

DIAGRAMS["interscale_hdp"] = f"""
digraph G {{
  graph [rankdir=TB, {FONT}, fontsize=11, nodesep=0.3, ranksep=0.35, pad=0.25];
  node [shape=box, style="rounded,filled", fillcolor="#f7fafc", color="{GREY}", {FONT}, fontsize=10];
  edge [color="{GREY}", arrowsize=0.6, {FONT}, fontsize=9];
  subgraph cluster_train {{ label="training (gallery pairs)"; style="rounded"; color="{GREY}";
    r10 [label="relation 1->0 (group 0)\\nF = HR Y, C = LR X\\ntargets: level-0 sub-bands of Y - WZP(X)", fillcolor="#ebf4ff"];
    r21 [label="relation 2->1 (group 1)\\nF = LR X, C = LL_1(X)/s\\ntargets: level-1 sub-bands of X - WZP(C)", fillcolor="#fff5f5"];
    atoms [label="shared atoms k = 1..K\\ngating N(f; m_k, v_k) on the coarse 5x5 pattern\\nGaussian operators w_b ~ N(x' b_kb, s2_kb)", fillcolor="#f0fff4"];
    hdp [label="beta ~ Dir(gamma/K), pi_g ~ Dir(alpha beta)\\nblocked Gibbs: z | (gating, operators, pi_g)"];
    r10 -> atoms; r21 -> atoms; hdp -> atoms [dir=none, style=dashed];
  }}
  subgraph cluster_test {{ label="up-scaling an LR image X"; style="rounded"; color="{GREY}";
    p10 [label="predict level-0 sub-bands of X\\n(group-0 weights, model averaging)"];
    p21 [label="predict level-1 sub-bands of X from LL_1(X)/s\\n(known answer: two-level decomposition)"];
    rho [label="rho_b = clip(<P_b, T_b> / <P_b, P_b>, 0, 1)"];
    out [label="level-0 sub-bands rho_b W_b -> inverse 2D-DWT"];
    p21 -> rho -> out; p10 -> out;
  }}
  atoms -> p10; atoms -> p21;
}}
"""

DIAGRAMS["level0_generation"] = f"""
digraph G {{
  graph [rankdir=LR, {FONT}, fontsize=11, nodesep=0.25, ranksep=0.4, pad=0.25];
  node [shape=box, style="rounded,filled", fillcolor="#f7fafc", color="{GREY}", {FONT}, fontsize=10];
  edge [color="{GREY}", arrowsize=0.6];
  lr [label="LR image X\\n(n x m)"];
  dec [label="two-level decomposition\\nrow-wise / column-wise LPF, HPF, down 2\\nLL2, (LH, HL, HH) levels 1-2"];
  op [label="inter-scale operators\\n(Gaussian mixture, self-validated)", fillcolor="#f0fff4"];
  ll0 [label="LL-0 = s X", fillcolor="#ebf4ff"];
  lh0 [label="LH-0"]; hl0 [label="HL-0"]; hh0 [label="HH-0"];
  syn [label="inverse 2D-DWT\\nup 2, column-wise / row-wise\\nLPF h, HPF g = qmf(h)"];
  hr [label="HR image\\n(2n x 2m)", fillcolor="#fffff0"];
  lr -> ll0; lr -> dec -> op; op -> lh0; op -> hl0; op -> hh0;
  ll0 -> syn; lh0 -> syn; hl0 -> syn; hh0 -> syn; syn -> hr;
}}
"""

DIAGRAMS["sequential_learning"] = f"""
digraph G {{
  graph [rankdir=LR, {FONT}, fontsize=11, nodesep=0.3, ranksep=0.35, pad=0.25];
  node [shape=box, style="rounded,filled", fillcolor="#f7fafc", color="{GREY}", {FONT}, fontsize=10];
  edge [color="{GREY}", arrowsize=0.6, {FONT}, fontsize=9];
  start [label="Daub-8 start\\ntwo-state seed\\n(CRP seating of pair 1)", fillcolor="#ebf4ff"];
  lm [label="LM fit of pair j\\nfrom the current filter"];
  obs [label="append a_j and its\\nLaplace precisions"];
  gib [label="8000 blocked Gibbs\\nsweeps on pairs 1..j", fillcolor="#fff5f5"];
  post [label="posterior mean ->\\nsymmetric filter"];
  start -> lm -> obs -> gib -> post;
  post -> lm [label="  j + 1", constraint=false];
}}
"""


DIAGRAMS["poisson_family"] = f"""
digraph G {{
  graph [rankdir=TB, {FONT}, fontsize=11, nodesep=0.25, ranksep=0.38, pad=0.25, newrank=true];
  node  [shape=box, style="rounded,filled", fillcolor="#f7fafc", color="{GREY}", {FONT}, fontsize=10];
  edge  [color="{GREY}", arrowsize=0.6, {FONT}, fontsize=8.5, fontcolor="{GREY}"];

  hpp [label="S1  homogeneous Poisson process\nN(t) ~ Poisson(lambda t), Exp(lambda) gaps,\nindependent increments", fillcolor="#ebf4ff", penwidth=1.6];
  ipp [label="S2  inhomogeneous Poisson process\nintensity lambda(t): thinning,\ntime change, time rescaling"];
  spp [label="S3  spatial Poisson process\npixel counts, photon-limited images"];
  ops [label="S4  superposition, thinning, marking\n(the Poisson property is kept)"];
  cpp [label="S5  compound Poisson process\nY = sum_(i <= N) D_i,  kappa_m = lambda E[D^m]\nPanjer recursion, FFT law", fillcolor="#fff5f5", penwidth=1.6];
  marks [fillcolor="#fffaf0", fontsize=9.5, label="marks D and the law of Y\\l  D = alpha: scaled Poisson\\l  D ~ N: Poisson mixture of Gaussians (article)\\l  D ~ Gamma: Tweedie, EMCCD gain\\l  D ~ Geom: Polya-Aeppli\\l  D ~ Log: negative binomial\\l  D = +-1: Skellam\\l"];
  mix [label="S6  mixed Poisson and Cox processes\nrandom intensity: negative binomial,\nlog-Gaussian Cox, compound Cox"];
  shot [label="S7  shot noise\nsum_i D_i h(t - tau_i), Campbell's theorem,\nphoton noise filtered by a PSF"];
  levy [label="S8  Levy view\nfinite Levy measure = CPP;\ngamma process = limit of CPPs"];
  dp [label="normalised gamma process\n= Dirichlet process (Ferguson)\nweak limit Dir(gamma/K)", fillcolor="#f0fff4"];
  hawkes [label="S9  Hawkes process\nself-exciting; Borel clusters,\nFano factor 1/(1 - n)^2"];
  ren [label="S10  discrete renewal steps\n1 + Poisson | 1 + NB(r) | geometric\nhazard, renewal density"];
  noise [label="S11  image-formation noise\nPoisson, Poisson-Gaussian, EMCCD,\nmixed, afterpulsing, filtered shot noise"];
  method [label="HDP-CPP super-resolution\ncluster weights | segment lengths |\ncluster values | noise removal", shape=box, style="rounded,filled,bold", fillcolor="#fefcbf", penwidth=2.0];

  {{ rank=same; ipp; spp; ops; hawkes; ren; }}
  {{ rank=same; cpp; mix; marks; }}
  {{ rank=same; shot; levy; noise; }}
  hpp -> ipp [label="lambda -> lambda(t)"];
  hpp -> spp [label="line -> plane"];
  hpp -> ops;
  ops -> cpp [label="mark and add"];
  marks -> cpp [arrowhead=none, style=dashed];
  ipp -> mix [label="random lambda"];
  cpp -> mix [label="compound Cox"];
  cpp -> shot [label="filter h"];
  cpp -> levy [label="Levy measure"];
  levy -> dp [label="normalise"];
  hpp -> hawkes [label="self-excitation"];
  hpp -> ren [label="gaps on the\nbin lattice"];
  spp -> noise; cpp -> noise; mix -> noise; shot -> noise; hawkes -> noise;
  dp -> method [label="cluster weights (HDP)", color="{BLUE}", fontcolor="{BLUE}"];
  ren -> method [label="segment lengths (HSMM)", color="{BLUE}", fontcolor="{BLUE}"];
  cpp -> method [label="Gaussian marks = jumps\nbetween cluster values", color="{BLUE}", fontcolor="{BLUE}"];
  noise -> method [label="variance-stabilised\ndenoising", color="{RED}", fontcolor="{RED}"];
}}
"""


def main() -> int:
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(DIAGRAMS)
    for name, src in DIAGRAMS.items():
        if name not in names:
            continue
        dot = OUT / f"{name}.dot"
        dot.write_bytes((src.strip() + "\n").encode("utf-8"))
        for fmt in ("png", "svg"):
            args = ["dot", f"-T{fmt}", str(dot), "-o", str(OUT / f"{name}.{fmt}")]
            if fmt == "png":
                args.insert(1, "-Gdpi=150")
            subprocess.run(args, check=True)
        print("wrote", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
