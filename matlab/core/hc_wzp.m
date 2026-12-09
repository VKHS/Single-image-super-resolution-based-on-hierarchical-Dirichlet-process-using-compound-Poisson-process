function Y = hc_wzp(X, h, scale)
%HC_WZP Wavelet zero padding: synthesis of LL = s X with zero details, A_h^T (s X) A_h.
[r, c] = size(X);
Ar = hc_analysis_matrix(h, scale * r, scale);
Ac = hc_analysis_matrix(h, scale * c, scale);
Y = full(Ar' * (scale * X) * Ac);
end
