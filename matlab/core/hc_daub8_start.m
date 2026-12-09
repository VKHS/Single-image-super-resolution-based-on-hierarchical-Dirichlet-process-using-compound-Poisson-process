function c = hc_daub8_start(spec)
%HC_DAUB8_START Half filter whose amplitude samples follow the Daub-8 magnitude.
%   x2: A_k = |H_db8(pi k / M)|; other s: the Daub-8 transition warped from pi/2 to pi/s.
w = spec.grid * spec.scale / 2;
A = sqrt(spec.scale / 2) * hc_daubechies_magnitude(min(w, pi), 8);
A(w > pi) = 0;
A(spec.fixed_bins) = spec.fixed_vals;
c = spec.Dinv * A;
end
