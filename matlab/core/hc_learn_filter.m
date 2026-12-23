function res = hc_learn_filter(pairs, spec, opts)
%HC_LEARN_FILTER Sequential HDP-CPP learning of the filter bank (filter_learning.learn_filter).
%   pairs: cell array {X, Y; ...} of LR-HR images.  opts.sweeps_per_pair (default 8000),
%   opts.burn_in_frac (0.5), opts.cfg (hc_hdpcpp_config), opts.fit: 'statistics' (default; the pairs through
%   their DCT statistics, docs/11, Theorem 15) or 'image' (hc_lm_fit, opts.lm_iters iterations, default 8).
if nargin < 3, opts = struct(); end
if ~isfield(opts, 'sweeps_per_pair'), opts.sweeps_per_pair = 8000; end
if ~isfield(opts, 'burn_in_frac'), opts.burn_in_frac = 0.5; end
if ~isfield(opts, 'cfg'), opts.cfg = hc_hdpcpp_config(); end
if ~isfield(opts, 'lm_iters'), opts.lm_iters = 8; end
if ~isfield(opts, 'fit'), opts.fit = 'statistics'; end
fr = spec.free; T = numel(fr); s = spec.scale;
c_start = hc_daub8_start(spec);
a_start = spec.D * c_start / sqrt(s);
st = hc_hdpcpp_state(opts.cfg);
z_seed = hc_two_state_seed(spec); z_seed = z_seed(fr)';
y_seed = a_start(fr)';
st = hc_hdpcpp_init(st, hc_node_stats(y_seed), z_seed);
J = size(pairs, 1);
Yobs = zeros(0, T); V = zeros(0, T);
c_cur = c_start; path = z_seed;
res.pair_amplitudes = zeros(J, spec.M);
res.posterior_amplitude = zeros(J, spec.M);
res.n_states = [];
started = false;
for j = 1:J
    if strcmp(opts.fit, 'statistics')
        [cj, ~, cov] = hc_ls_filter(hc_pair_statistics(pairs{j, 1}, pairs{j, 2}, spec), spec, c_cur);
    else
        [cj, ~, cov] = hc_lm_fit(pairs{j, 1}, pairs{j, 2}, spec, c_cur, opts.lm_iters);
    end
    aj = spec.D * cj / sqrt(s);
    res.pair_amplitudes(j, :) = aj';
    Yobs(end + 1, :) = aj(fr)'; %#ok<AGROW>
    V(end + 1, :) = max(diag(cov)', 1e-300); %#ok<AGROW>
    if all(isinf(V(end, :)))                              % an image without an edge: the filter stays as it is
        res.pair_amplitudes(j, :) = (spec.D * c_cur / sqrt(s))';
        res.posterior_amplitude(j, :) = res.pair_amplitudes(j, :);
        continue
    end
    W = median(V(isfinite(V))) ./ V;                      % weight 0: a missing observation
    ns = hc_node_stats(Yobs, W);
    if ~started
        path = hc_crp_seat(st, aj(fr)', y_seed, z_seed);
        st = hc_hdpcpp_init(st, ns, path);
        started = true;
    end
    nsw = opts.sweeps_per_pair; burn = floor(opts.burn_in_frac * nsw);
    acc = zeros(1, T); cnt = 0;
    for it = 1:nsw
        [st, ~, info] = hc_hdpcpp_sweep(st, ns);
        res.n_states(end + 1) = info.n_states;
        if it > burn
            acc = acc + st.mu(info.z); cnt = cnt + 1;
        end
    end
    a_post = a_start; a_post(fr) = acc / cnt;
    A = a_post * sqrt(s); A(spec.fixed_bins) = spec.fixed_vals;
    c_cur = spec.Dinv * A;                                % symmetrising step
    res.posterior_amplitude(j, :) = a_post';
end
res.c = c_cur; res.c_start = c_start; res.state = st;
end
