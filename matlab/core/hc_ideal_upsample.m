function Y = hc_ideal_upsample(X, s)
%HC_IDEAL_UPSAMPLE Band-limited (DCT zero-padding) interpolation, the inverse of hc_ideal_degrade.
[r, c] = size(X);
F = zeros(s * r, s * c);
F(1:r, 1:c) = hc_dct_matrix(r) * X * hc_dct_matrix(c)';
Y = hc_dct_matrix(s * r)' * F * hc_dct_matrix(s * c) * s;
end
