function st = hc_hdpcpp_init(st, ns, z)
%HC_HDPCPP_INIT Deterministic initialisation from a hard path z (1-based states).
cfg = st.cfg; K = cfg.K;
z = z(:)';
n = accumarray(z', ns.n', [K 1])'; sw = accumarray(z', ns.sw', [K 1])';
swy = accumarray(z', ns.swy', [K 1])'; swyy = accumarray(z', ns.swyy', [K 1])';
kn = cfg.k0 + sw; mn = (cfg.k0 * cfg.m0 + swy) ./ kn;
an = cfg.a0 + 0.5 * n; bn = cfg.b0 + 0.5 * max(cfg.k0 * cfg.m0 ^ 2 + swyy - kn .* mn .^ 2, 0);
used = n > 0;
st.mu(used) = mn(used); st.mu(~used) = cfg.m0;
st.sig2(used) = bn(used) ./ max(an(used) - 1, 1e-3); st.sig2(~used) = cfg.b0 / max(cfg.a0 - 1, 1e-3);
% runs of the path
starts = [1, find(diff(z) ~= 0) + 1];
lens = diff([starts, numel(z) + 1]);
states = z(starts);
nseg = accumarray(states', 1, [K 1])'; sumn = accumarray(states', lens' - 1, [K 1])';
st.lam = (cfg.a_lam + sumn) ./ (cfg.b_lam + nseg);
st.lam(nseg == 0) = cfg.a_lam / cfg.b_lam;
ntr = ones(K, K);
for q = 1:numel(states) - 1, ntr(states(q), states(q + 1)) = ntr(states(q), states(q + 1)) + 1; end
ntr(logical(eye(K))) = 1;
st.pibar = ntr ./ sum(ntr, 2);
n0 = ones(1, K); n0(states(1)) = n0(states(1)) + 1;
st.pi0 = n0 / sum(n0);
occ = accumarray(z', 1, [K 1])';
st.beta = (occ + st.gamma / K) / sum(occ + st.gamma / K);
end
