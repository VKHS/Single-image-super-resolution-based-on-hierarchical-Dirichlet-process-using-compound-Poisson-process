function [logp, logS] = hc_hdpcpp_durations(st, T)
%HC_HDPCPP_DURATIONS log p_k(d) and log P(D_k >= d), rows d = 0..T (CPP steps d = 1 + Poisson(lambda_k);
%   'geometric': HMM steps; 'negbin': d = 1 + NB(r_k, p_k), p_k = r_k / (r_k + lambda_k)).
lam = st.lam(:)';
d = (0:T)';
if strcmp(st.cfg.duration, 'negbin')
    r = st.r(:)';
    p = r ./ (r + lam);
    n = d - 1;
    nn = max(n, 0);
    logp = gammaln(nn + r) - gammaln(repmat(r, T + 1, 1)) - gammaln(nn + 1) + repmat(r .* log(p), T + 1, 1) ...
           + nn * log1p(-p);
    logp(n < 0, :) = -inf;
    surv = ones(T + 1, numel(lam));
    for q = 1:T + 1
        if n(q) >= 1, surv(q, :) = betainc(1 - p, n(q) * ones(size(r)), r); end
    end
    logS = log(max(surv, 1e-300));
    logS(1, :) = -inf;
elseif strcmp(st.cfg.duration, 'poisson')
    n = d - 1;
    logp = n * log(lam) - lam - gammaln(max(n, 0) + 1);
    logp(n < 0, :) = -inf;
    surv = ones(T + 1, numel(lam));
    for r = 1:T + 1
        if n(r) >= 1, surv(r, :) = gammainc(lam, n(r)); end
    end
    logS = log(max(surv, 1e-300));
    logS(1, :) = -inf;
else
    p = 1 ./ (1 + lam);
    logp = log(p) + (d - 1) * log1p(-p);
    logS = (d - 1) * log1p(-p);
    logp(1, :) = -inf; logS(1, :) = -inf;
end
end
