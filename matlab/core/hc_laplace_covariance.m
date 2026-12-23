function cov = hc_laplace_covariance(JTJ, sigma2, energy)
%HC_LAPLACE_COVARIANCE sigma^2 (J'J)^-1, infinite variance for coefficients about which the pair says nothing.
%   An image without an edge has neither curvature nor residual: its precision is 0/0, and pinv alone would turn
%   that into a variance of 0, an infinite weight.  energy: squared norm of the HR image (filter_learning.py).
cov = sigma2 * pinv(JTJ);
b = find(diag(JTJ) <= 1e-12 * energy);
cov(b, :) = 0;
cov(:, b) = 0;
for k = b(:)', cov(k, k) = Inf; end
end
