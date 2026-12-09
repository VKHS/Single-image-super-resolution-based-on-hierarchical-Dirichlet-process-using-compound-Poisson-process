function X = hc_ideal_degrade(Y, s)
%HC_IDEAL_DEGRADE Ideal low-pass at pi/s and pixel-centre decimation by s (exact in the DCT-II domain).
%   X = (1/s) IDCT_{n/s}( DCT_n(Y)(1:n/s, 1:m/s) ), orthonormal transforms.
[R, C] = size(Y);
Cf = hc_dct_matrix(R) * Y * hc_dct_matrix(C)';
r = R / s; c = C / s;
X = hc_dct_matrix(r)' * Cf(1:r, 1:c) * hc_dct_matrix(c) / s;
end
