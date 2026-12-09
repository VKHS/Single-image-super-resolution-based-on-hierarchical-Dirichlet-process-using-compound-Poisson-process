function D = hc_gat(y, a, sigma_r)
%HC_GAT Generalised Anscombe transform for y = sum_{i<=N} D_i + n_r (dispersion a, read noise sigma_r).
if nargin < 3, sigma_r = 0; end
D = (2 / a) * sqrt(max(a * y + 0.375 * a ^ 2 + sigma_r ^ 2, 0));
end
