function X = hc_denoise(X, bank, s, a, sigma_r, levels)
%HC_DENOISE Remove compound-Poisson noise: GAT, two-state shrinkage of a two-level learned decomposition, inverse GAT.
%   a: dispersion (scalar), or a law of hc_compound_noise: transform matched to its marks (hc_matched_vst).
if nargin < 5 || isempty(sigma_r), sigma_r = 0; end
if nargin < 6, levels = 2; end
if isstruct(a)
    v = hc_matched_vst(a, 1.25 * max(max(X(:)), 4 * a.a));
    X = hc_denoise_vst(X, bank, s, v.forward, v.inverse, levels);
else
    X = hc_denoise_vst(X, bank, s, @(y) hc_gat(y, a, sigma_r), @(D) hc_inverse_gat(D, a, sigma_r), levels);
end
end
