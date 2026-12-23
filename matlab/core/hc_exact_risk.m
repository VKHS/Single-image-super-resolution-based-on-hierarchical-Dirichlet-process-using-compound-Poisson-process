function R = hc_exact_risk(S, a1, a2, g1, g2, s, nu)
%HC_EXACT_RISK Exact mean squared error per pixel of a separable linear up-scaler (docs/11, Theorem 14).
%   S: variances of the orthonormal DCT-II coefficients of the HR image (uncorrelated coefficients);
%   a1, a2 / g1, g2: amplitudes of the interpolator / degradation at pi u / N along rows and columns
%   (hc_amplitude); nu: variance of white noise on the LR image (default 0).
if nargin < 7, nu = 0; end
[N1, N2] = size(S);
f1 = hc_fold(N1, s); f2 = hc_fold(N2, s);
P1 = accumarray(f1.v(:), (f1.weight(:) .* a1(:)) .^ 2, [f1.n 1]);
P2 = accumarray(f2.v(:), (f2.weight(:) .* a2(:)) .^ 2, [f2.n 1]);
F1 = sparse(f1.v, 1:N1, (f1.weight(:) .* g1(:))' .^ 2, f1.n, N1);
F2 = sparse(f2.v, 1:N2, (f2.weight(:) .* g2(:))' .^ 2, f2.n, N2);
xx = full(F1 * S * F2') + nu * s ^ 2;
cross = (f1.weight(:) .^ 2 .* a1(:) .* g1(:))' * S * (f2.weight(:) .^ 2 .* a2(:) .* g2(:));
R = (sum(S(:)) - 2 * cross + P1' * xx * P2) / (N1 * N2);
end
