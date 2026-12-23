function st = hc_pair_statistics(X, Y, spec)
%HC_PAIR_STATISTICS Sufficient statistics (yy, B, Q) of an LR-HR pair (docs/11, Theorem 15; theory/risk.py).
%   SSE(a) = yy - 2 a' B a + (a kron a)' Q (a kron a) for the normalised amplitudes a (M x 1); statistics add.
s = spec.scale; M = spec.M;
[N1, N2] = size(Y);
y = hc_dct_matrix(N1) * Y * hc_dct_matrix(N2)';
x = s * hc_dct_matrix(N1 / s) * X * hc_dct_matrix(N2 / s)';
[K1, T1, v1] = basis(spec, N1); [K2, T2, v2] = basis(spec, N2);
st.yy = sum(y(:) .^ 2);
st.B = K1 * (y .* x(v1, v2)) * K2';
st.Q = T1' * (x .^ 2) * T2;                              % (M^2 x M^2): rows (k, k'), columns (l, l')
st.pixels = numel(Y); st.M = M;
end

function [K, T, v] = basis(spec, N)
f = hc_fold(N, spec.scale); M = spec.M;
K = ((cos(f.omega(:) * spec.taps) .* spec.weights) * spec.Dinv)';
Kw = K .* f.weight;
T = zeros(f.n, M * M);
for k = 1:M
    for q = 1:M
        T(:, k + (q - 1) * M) = accumarray(f.v(:), (Kw(k, :) .* Kw(q, :))', [f.n 1]);
    end
end
K = Kw .* f.sign; v = f.v;
end
