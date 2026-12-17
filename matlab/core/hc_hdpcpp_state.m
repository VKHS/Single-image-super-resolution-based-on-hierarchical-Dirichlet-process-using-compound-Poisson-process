function st = hc_hdpcpp_state(cfg)
%HC_HDPCPP_STATE Initial state of the weak-limit HDP-CPP sampler.
K = cfg.K;
st.cfg = cfg;
st.beta = ones(1, K) / K;
st.pi0 = ones(1, K) / K;
st.pibar = ones(K, K) / K;
st.mu = cfg.m0 * ones(1, K);
st.sig2 = cfg.b0 / max(cfg.a0 - 1, 1e-3) * ones(1, K);
st.lam = cfg.a_lam / cfg.b_lam * ones(1, K);
st.r = cfg.nb_shape * ones(1, K);          % shapes of the negative-binomial steps (duration 'negbin')
st.alpha = cfg.alpha;
st.gamma = cfg.gamma;
end
