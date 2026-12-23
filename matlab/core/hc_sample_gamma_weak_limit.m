function gamma = hc_sample_gamma_weak_limit(gamma, mk, a, b)
%HC_SAMPLE_GAMMA_WEAK_LIMIT gamma | table counts of the K atoms, beta ~ Dir(gamma/K, ..) integrated out.
%   gamma ~ Gamma(a + sum m', b - log w), m'_k ~ CRT(m_k, gamma / K), w ~ Beta(gamma, sum m_k)
%   (docs/11, Theorem 11; hdp.sample_gamma_weak_limit).
if nargin < 3, a = 1; b = 1; end
second = sum(hc_crt(mk, gamma / numel(mk)));
gamma = hc_rand_gamma(a + second) / (b + hc_rand_neg_log_beta(gamma, sum(mk)));
end
