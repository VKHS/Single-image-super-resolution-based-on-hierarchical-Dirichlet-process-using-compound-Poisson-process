function ism = hc_train_interscale(pairs, h, bank, s, cfg)
%HC_TRAIN_INTERSCALE Blocked Gibbs sampling of the inter-scale HDP mixture of Gaussian operators.
%   Groups: relation 1->0 (F = HR, C = LR; group 1) and relation 2->1 (F = LR, C = LL_1(LR)/s; group 2).
%   Returns the fields is_* that hc_interscale_predict reads.
Zs = {}; Ws = {}; gs = {};
for r = 1:numel(cfg.relations)
    Zr = []; Wr = [];
    for j = 1:size(pairs, 1)
        X = pairs{j, 1}; Y = pairs{j, 2};
        if strcmp(cfg.relations{r}, '10')
            [Z, W] = hc_relation_data(Y, X, h, bank, s, cfg.patch, cfg.cg_iters);
        else
            [Z, W] = hc_relation_data(X, hc_coarse_of(X, h, s), h, bank, s, cfg.patch, cfg.cg_iters);
        end
        Zr = [Zr; Z]; Wr = [Wr; W]; %#ok<AGROW>
    end
    idx = randperm(size(Zr, 1), min(cfg.n_per_relation, size(Zr, 1)));
    Zs{end + 1} = Zr(idx, :); Ws{end + 1} = Wr(idx, :); %#ok<AGROW>
    gs{end + 1} = (1 + ~strcmp(cfg.relations{r}, '10')) * ones(numel(idx), 1); %#ok<AGROW>
end
Z = cat(1, Zs{:}); W = cat(1, Ws{:}); g = cat(1, gs{:});
if all(g == 2), g(:) = 1; end
G = max(g);
nrm = sqrt(sum(Z .^ 2, 2));
Fr = [Z ./ (nrm + cfg.eps), log(cfg.eps + nrm)];
f_mean = mean(Fr, 1); f_std = std(Fr, 1, 1) + 1e-9;
F = (Fr - f_mean) ./ f_std;
x_scale = sqrt(mean(Z(:) .^ 2)) + 1e-9; w_scale = sqrt(mean(W(:) .^ 2)) + 1e-9;
Xr = [Z / x_scale, ones(size(Z, 1), 1)]; Wn = W / w_scale;
[N, d] = size(F); p = size(Xr, 2); nb = size(Wn, 2); K = cfg.K;
sub = randperm(N, min(N, 20000));
[~, cent] = hc_kmeanspp(F(sub, :), K, 5);
[~, z] = min(sum(F .^ 2, 2) - 2 * F * cent' + sum(cent .^ 2, 2)', [], 2);
beta = ones(1, K) / K; pis = ones(G, K) / K; alpha = cfg.alpha; gamma = cfg.gamma;
m = zeros(K, d); v = ones(K, d); B = zeros(K, p, nb); s2 = ones(K, nb);
keep_every = max(1, floor((cfg.sweeps - cfg.burn_in) / max(cfg.keep, 1)));
S = 0;
ism.is_pi0 = zeros(cfg.keep, K); ism.is_m = zeros(cfg.keep, K, d); ism.is_v = zeros(cfg.keep, K, d);
ism.is_B = zeros(cfg.keep, K, p, nb); ism.is_s2 = zeros(cfg.keep, K, nb);
for it = 0:cfg.sweeps - 1
    for k = 1:K
        sel = z == k; nk = sum(sel);
        Fk = F(sel, :);
        kn = cfg.kf0 + nk; mn = sum(Fk, 1) / kn;
        an = cfg.af0 + 0.5 * nk; bn = cfg.bf0 + 0.5 * max(sum(Fk .^ 2, 1) - kn * mn .^ 2, 0);
        v(k, :) = bn ./ hc_rand_gamma(an * ones(1, d));
        m(k, :) = mn + sqrt(v(k, :) / kn) .* randn(1, d);
        Xk = Xr(sel, :); Wk = Wn(sel, :);
        Ln = cfg.lam0 * eye(p) + Xk' * Xk;
        Lc = chol(Ln, 'lower');
        XtW = Xk' * Wk; mu = Ln \ XtW;
        cn = cfg.c0 + 0.5 * nk;
        dn = cfg.d0 + 0.5 * max(sum(Wk .^ 2, 1) - sum(XtW .* mu, 1), 0);
        s2(k, :) = dn ./ hc_rand_gamma(cn * ones(1, nb));
        B(k, :, :) = reshape(mu + (Lc' \ randn(p, nb)) .* sqrt(s2(k, :)), 1, p, nb);
    end
    iv = 1 ./ v;
    lg = -0.5 * (F .^ 2) * iv' + F * (m .* iv)' - 0.5 * sum(m .^ 2 .* iv + log(v), 2)';
    lr = zeros(N, K);
    for b = 1:nb
        res = Wn(:, b) - Xr * reshape(B(:, :, b), K, p)';
        lr = lr - 0.5 * (log(2 * pi * s2(:, b))' + res .^ 2 ./ s2(:, b)');
    end
    z = hc_rand_categorical(lg + lr + log(max(pis(g, :), 1e-300)));
    counts = zeros(G, K);
    for gg = 1:G, counts(gg, :) = accumarray(z(g == gg), 1, [K 1])'; end
    mt = hc_crt(counts, alpha * repmat(beta, G, 1));
    if cfg.exact_hyper                                   % concentrations before the weights (docs/11, Theorem 11)
        gamma = hc_sample_gamma_weak_limit(gamma, sum(mt, 1));
        alpha = hc_sample_concentrations(alpha, 1, counts, mt);
        beta = hc_rand_dirichlet_log(gamma / K + sum(mt, 1));
        for gg = 1:G, pis(gg, :) = hc_rand_dirichlet_log(alpha * beta + counts(gg, :)); end
    else                                                 % release 1.0
        beta = hc_rand_dirichlet(gamma / K + sum(mt, 1));
        for gg = 1:G, pis(gg, :) = hc_rand_dirichlet(alpha * beta + counts(gg, :)); end
        [alpha, gamma] = hc_sample_concentrations(alpha, gamma, counts, mt);
    end
    if it >= cfg.burn_in && mod(it - cfg.burn_in, keep_every) == 0 && S < cfg.keep
        S = S + 1;
        ism.is_pi0(S, :) = pis(1, :); ism.is_m(S, :, :) = reshape(m, 1, K, d);
        ism.is_v(S, :, :) = reshape(v, 1, K, d); ism.is_B(S, :, :, :) = reshape(B, 1, K, p, nb);
        ism.is_s2(S, :, :) = reshape(s2, 1, K, nb);
    end
end
if S == 0
    S = 1; ism.is_pi0(1, :) = pis(1, :); ism.is_m(1, :, :) = reshape(m, 1, K, d);
    ism.is_v(1, :, :) = reshape(v, 1, K, d); ism.is_B(1, :, :, :) = reshape(B, 1, K, p, nb);
    ism.is_s2(1, :, :) = reshape(s2, 1, K, nb);
end
ism.is_pi0 = ism.is_pi0(1:S, :); ism.is_m = ism.is_m(1:S, :, :); ism.is_v = ism.is_v(1:S, :, :);
ism.is_B = ism.is_B(1:S, :, :, :); ism.is_s2 = ism.is_s2(1:S, :, :);
ism.is_f_mean = f_mean; ism.is_f_std = f_std; ism.is_x_scale = x_scale; ism.is_w_scale = w_scale;
ism.is_patch = cfg.patch; ism.is_eps = cfg.eps; ism.is_scale = s;
ism.occupancy = accumarray(z, 1, [K 1])';
end
