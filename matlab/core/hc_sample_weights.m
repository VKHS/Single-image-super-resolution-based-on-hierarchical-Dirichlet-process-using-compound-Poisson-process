function st = hc_sample_weights(st, first, n)
%HC_SAMPLE_WEIGHTS Exact update of gamma, alpha and the weights of the HDP-CPP (docs/11, Theorem 11).
%   first: state of the first segment; n: K x K transition counts between segments (zero diagonal).
%   With w_j ~ Beta(alpha (1 - beta_j), n_j), L_j = -log w_j, the tables of the self-transitions that the
%   semi-Markov chain skips are Poisson(alpha beta_j L_j), and gamma, beta, alpha have conjugate updates.
cfg = st.cfg; K = cfg.K;
dep = sum(n, 2)';
L = zeros(1, K);
for j = find(dep > 0)
    L(j) = hc_rand_neg_log_beta(st.alpha * sum(st.beta([1:j-1, j+1:K])), dep(j));
end
m = hc_crt(n, st.alpha * repmat(st.beta, K, 1));
m(1:K + 1:end) = hc_rand_poisson(st.alpha * st.beta .* L);
tables = sum(m, 1);
tables(first) = tables(first) + 1;                       % the first segment opens one table of its state
if cfg.resample_hyper
    st.gamma = hc_sample_gamma_weak_limit(st.gamma, tables);
    st.alpha = hc_rand_gamma(1 + sum(m(:))) / (1 + sum(L));
end
st.beta = hc_rand_dirichlet_log(st.gamma / K + tables);
c0 = st.alpha * st.beta; c0(first) = c0(first) + 1;
st.pi0 = hc_rand_dirichlet_log(c0);
st.pibar = zeros(K, K);                                  % law of the next state: zero diagonal
for j = 1:K
    o = [1:j-1, j+1:K];
    if K > 1, st.pibar(j, o) = hc_rand_dirichlet_log(st.alpha * st.beta(o) + n(j, o)); end
end
end
