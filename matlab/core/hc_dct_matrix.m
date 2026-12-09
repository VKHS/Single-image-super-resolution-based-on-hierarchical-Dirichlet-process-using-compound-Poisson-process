function D = hc_dct_matrix(N)
%HC_DCT_MATRIX Orthonormal DCT-II matrix (N x N): X_dct = D * x.
[n, k] = meshgrid(0:N-1, 0:N-1);
D = sqrt(2 / N) * cos(pi * k .* (2 * n + 1) / (2 * N));
D(1, :) = sqrt(1 / N);
end
