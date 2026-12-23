function [st, segs, info] = hc_hdpcpp_sweep(st, ns)
%HC_HDPCPP_SWEEP One blocked Gibbs sweep of the HDP-CPP (see hdpcpp.py).
%   1 segmentation (backward messages, forward sampling), 2 (mu, sigma2), 3 CPP rates lambda,
%   4 CRT tables, gamma and alpha with the weights integrated out, 5 beta, pi0, pi (hc_sample_weights).
%   cfg.exact_hyper = false keeps the order of release 1.0 (weights first, concentrations last).
cfg = st.cfg; K = cfg.K;
mu = st.mu; s2 = st.sig2;
quad = ns.swyy' - 2 * ns.swy' * mu + ns.sw' * mu .^ 2;
ell = -0.5 * ns.n' * log(2 * pi * s2) + 0.5 * ns.slogw' - quad ./ (2 * s2);
T = size(ell, 1);
[Lc, logp, logS, Bstar, B] = hc_hdpcpp_backward(st, ell);
logPi = log(hc_hdpcpp_transitions(st));
segs = zeros(0, 4);                     % [start (1-based), length, state, censored]
t = 1; prev = 0;
while t <= T
    if prev == 0, lp = log(st.pi0) + Bstar(t, :); else, lp = logPi(prev, :) + Bstar(t, :); end
    k = hc_rand_categorical(lp);
    D = T - t + 1;
    dur = logp(2:D + 1, k); dur(D) = logS(D + 1, k);
    lpd = dur + (Lc(t + 1:T + 1, k) - Lc(t, k)) + B(t + 1:T + 1, k);
    d = hc_rand_categorical(lpd');
    segs(end + 1, :) = [t, d, k, t + d - 1 == T]; %#ok<AGROW>
    t = t + d; prev = k;
end
z = zeros(1, T);
for q = 1:size(segs, 1), z(segs(q, 1):segs(q, 1) + segs(q, 2) - 1) = segs(q, 3); end
info.loglik = sum(ell(sub2ind(size(ell), 1:T, z)));
% ---- mixture parameters
n = accumarray(z', ns.n', [K 1])'; sw = accumarray(z', ns.sw', [K 1])';
swy = accumarray(z', ns.swy', [K 1])'; swyy = accumarray(z', ns.swyy', [K 1])';
kn = cfg.k0 + sw; mn = (cfg.k0 * cfg.m0 + swy) ./ kn;
an = cfg.a0 + 0.5 * n; bn = cfg.b0 + 0.5 * max(cfg.k0 * cfg.m0 ^ 2 + swyy - kn .* mn .^ 2, 0);
st.sig2 = bn ./ hc_rand_gamma(an);
st.mu = mn + sqrt(st.sig2 ./ kn) .* randn(1, K);
% ---- CPP rates (right-censored last segment completed by a truncated draw)
nseg = zeros(1, K); sumn = zeros(1, K); steps = cell(1, K);
for q = 1:size(segs, 1)
    k = segs(q, 3); d = segs(q, 2);
    if segs(q, 4), d = complete_duration(st, d, k); end
    nseg(k) = nseg(k) + 1; sumn(k) = sumn(k) + d - 1; steps{k}(end + 1) = d - 1;
end
if strcmp(cfg.duration, 'poisson')
    st.lam = hc_rand_gamma(cfg.a_lam + sumn) ./ (cfg.b_lam + nseg);
elseif strcmp(cfg.duration, 'negbin')
    if cfg.nb_learn_shape
        % r_k | steps on the grid with p_k ~ Beta(1, 1) integrated out
        g = cfg.nb_shape_grid(:);
        for k = 1:K
            nk = steps{k};
            lw = zeros(numel(g), 1);
            if ~isempty(nk)
                lw = sum(gammaln(nk + g) - gammaln(repmat(g, 1, numel(nk))) - gammaln(repmat(nk, numel(g), 1) + 1), 2);
            end
            lw = lw + gammaln(1 + g * nseg(k)) + gammaln(1 + sumn(k)) - gammaln(2 + g * nseg(k) + sumn(k));
            st.r(k) = g(hc_rand_categorical(lw'));
        end
    end
    ga = hc_rand_gamma(1 + st.r .* nseg); gb = hc_rand_gamma(1 + sumn);
    p = ga ./ (ga + gb);
    st.lam = st.r .* (1 - p) ./ max(p, 1e-12);
else
    ga = hc_rand_gamma(1 + nseg); gb = hc_rand_gamma(1 + sumn);
    p = ga ./ (ga + gb);
    st.lam = (1 - p) ./ max(p, 1e-12);
end
st.lam = max(st.lam, 1e-6);
% ---- concentrations and weights
ntr = zeros(K, K); n0 = zeros(1, K); n0(segs(1, 3)) = 1;
for q = 1:size(segs, 1) - 1, ntr(segs(q, 3), segs(q + 1, 3)) = ntr(segs(q, 3), segs(q + 1, 3)) + 1; end
if cfg.exact_hyper
    st = hc_sample_weights(st, segs(1, 3), ntr);
else                                                     % release 1.0: auxiliary self-transition counts
    dep = sum(ntr, 2);
    for j = find(dep' > 0)
        pjj = min(max(st.pibar(j, j), 1e-12), 1 - 1e-9);
        ntr(j, j) = hc_rand_poisson(hc_rand_gamma(dep(j)) * pjj / (1 - pjj));
    end
    counts = [n0; ntr];
    m = hc_crt(counts, st.alpha * repmat(st.beta, K + 1, 1));
    st.beta = hc_rand_dirichlet(st.gamma / K + sum(m, 1));
    st.pi0 = hc_rand_dirichlet(st.alpha * st.beta + n0);
    for j = 1:K, st.pibar(j, :) = hc_rand_dirichlet(st.alpha * st.beta + ntr(j, :)); end
    if cfg.resample_hyper
        [st.alpha, st.gamma] = hc_sample_concentrations(st.alpha, st.gamma, counts, m);
    end
end
info.n_states = numel(unique(z));
info.z = z;
end

function d = complete_duration(st, d_obs, k)
lam = st.lam(k);
if any(strcmp(st.cfg.duration, {'poisson', 'negbin'}))
    n0 = d_obs - 1;
    if strcmp(st.cfg.duration, 'poisson')
        cdf = @(x) gammainc(lam, x + 1, 'upper');
    else
        r = st.r(k); pk = r / (r + lam);
        cdf = @(x) betainc(pk, r, x + 1);               % P(NB(r, p) <= x)
    end
    if n0 > 0, lo = cdf(n0 - 1); else, lo = 0; end
    u = lo + (1 - lo) * rand();
    nn = n0;
    while cdf(nn) < u && nn < n0 + 1000, nn = nn + 1; end
    d = nn + 1;
else
    p = 1 / (1 + lam);
    d = d_obs + floor(log(rand()) / log1p(-p));
end
end
