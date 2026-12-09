function z = hc_crp_seat(st, y, y_seed, z_seed)
%HC_CRP_SEAT Seat observations one at a time with the CRP conditionals, Eqs. (10)-(13).
cfg = st.cfg; K = cfg.K;
cnt = accumarray(z_seed(:), 1, [K 1])';
sy = accumarray(z_seed(:), y_seed(:), [K 1])';
prior_var = cfg.b0 / max(cfg.a0 - 1, 1e-3);
z = zeros(size(y));
for i = 1:numel(y)
    x = y(i); ntot = sum(cnt); occ = cnt > 0;
    kn = cfg.k0 + cnt; mk = (cfg.k0 * cfg.m0 + sy) ./ kn; vk = st.sig2 .* (1 + 1 ./ kn);
    lw = -inf(1, K);
    lw(occ) = log(cnt(occ) / (ntot + st.alpha)) - 0.5 * log(2 * pi * vk(occ)) - 0.5 * (x - mk(occ)) .^ 2 ./ vk(occ);
    free = find(~occ, 1);
    if ~isempty(free)
        v0 = prior_var * (1 + 1 / cfg.k0);
        lw(free) = log(st.alpha / (ntot + st.alpha)) - 0.5 * log(2 * pi * v0) - 0.5 * (x - cfg.m0) ^ 2 / v0;
    end
    k = hc_rand_categorical(lw);
    z(i) = k; cnt(k) = cnt(k) + 1; sy(k) = sy(k) + x;
end
end
