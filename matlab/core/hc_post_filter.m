function Y = hc_post_filter(Y, sigma)
%HC_POST_FILTER Gaussian low-pass (half-sample symmetric border, radius round(4 sigma)) - scipy gaussian_filter.
if sigma <= 0, return; end
r = floor(4 * sigma + 0.5);
x = -r:r;
g = exp(-x .^ 2 / (2 * sigma ^ 2));
g = g / sum(g);
[R, C] = size(Y);
ri = sym_index(-r + 1:R + r, R);
ci = sym_index(-r + 1:C + r, C);
Yp = Y(ri, ci);
Y = conv2(g, g, Yp, 'valid');
end

function idx = sym_index(i, n)
i = mod(i - 1, 2 * n);
idx = i + 1;
idx(i >= n) = 2 * n - i(i >= n);
end
