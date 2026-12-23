function g = hc_rand_log_gamma(a)
%HC_RAND_LOG_GAMMA Logarithm of Gamma(a, 1) draws, G(a) = G(a + 1) U^(1/a): accurate for tiny shapes.
a = max(a, 1e-290);
g = log(hc_rand_gamma(a + 1)) + log(rand(size(a))) ./ a;
end
