function f = hc_fold(N, s)
%HC_FOLD Folding of the N = s n DCT-II indices onto n LR indices (docs/11, Theorem 13; theory/risk.py).
%   f.v (1-based LR index), f.sign, f.weight (1, sqrt(2) or 0), f.omega = pi u / N.
n = N / s; u = 0:N - 1;
r = mod(u, 2 * n); j = floor(u / (2 * n));
v = r; v(r >= n) = 2 * n - r(r >= n);
f.sign = (-1) .^ (j + (r >= n));
f.weight = ones(1, N);
f.weight(v == 0 & u > 0) = sqrt(2);
f.weight(v == n) = 0;
v(v == n) = 0;
f.v = v + 1; f.n = n; f.N = N; f.s = s;
f.omega = pi * u / N;
end
