function L = hc_rand_neg_log_beta(a, b)
%HC_RAND_NEG_LOG_BETA -log w for w ~ Beta(a, b), without underflow for small a or large b.
x = hc_rand_log_gamma(a); y = hc_rand_log_gamma(b);
if x > y, L = log1p(exp(y - x)); else, L = (y - x) + log1p(exp(x - y)); end
end
