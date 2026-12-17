function y = hc_inverse_gat(D, a, sigma_r)
%HC_INVERSE_GAT Closed-form approximation of the exact unbiased inverse (Makitalo and Foi 2013).
if nargin < 3, sigma_r = 0; end
D = max(D, sqrt(1.5));          % E[f(y) | x] >= f(0) = 2 sqrt(3/8): smaller D maps to x = 0
s = sigma_r / a;
z = 0.25 * D .^ 2 + 0.25 * sqrt(1.5) ./ D - 1.375 ./ D .^ 2 + 0.625 * sqrt(1.5) ./ D .^ 3 - 0.125 - s ^ 2;
y = a * max(z, 0);
end
