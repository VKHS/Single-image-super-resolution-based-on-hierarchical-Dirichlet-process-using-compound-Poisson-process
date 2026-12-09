function H = hc_daubechies_magnitude(w, N)
%HC_DAUBECHIES_MAGNITUDE |H(w)| of the Daubechies scaling filter with N vanishing moments.
if nargin < 2, N = 8; end
y = sin(w / 2) .^ 2;
P = zeros(size(y));
for k = 0:N-1
    P = P + nchoosek(N - 1 + k, k) * y .^ k;
end
H = sqrt(max(2 * cos(w / 2) .^ (2 * N) .* P, 0));
end
