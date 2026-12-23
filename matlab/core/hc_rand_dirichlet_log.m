function p = hc_rand_dirichlet_log(conc)
%HC_RAND_DIRICHLET_LOG Dirichlet draw from log-gamma variates: exact for any concentration > 0.
g = hc_rand_log_gamma(conc);
p = exp(g - max(g));
p = p / sum(p);
end
