function p = hc_rand_dirichlet(conc)
%HC_RAND_DIRICHLET Dirichlet draw tolerant to tiny concentrations.
g = hc_rand_gamma(max(conc, 1e-12));
if sum(g) <= 0 || ~isfinite(sum(g))
    g = zeros(size(conc)); [~, k] = max(conc); g(k) = 1;
end
p = g / sum(g);
end
